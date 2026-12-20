import json
from pathlib import Path

from ldm_tts.hub.service import HubService, preset


class Inventory:
    free = 1000
    stale = False
    def snapshot(self):
        return {'devices':[dict(index=4,uuid='GPU-test',total_mib=100000,free_mib=self.free)],
                'age_seconds':20 if self.stale else 0,'stale':self.stale}


def make(tmp_path):
    config = json.loads(Path('config/hub/h20-resources.example.json').read_text())
    hub = HubService(tmp_path/'hub', resource_config=config)
    hub.resources.inventory = Inventory()
    hub.resources.category = lambda route:'design'
    routes = preset('mock');routes['mock_enabled']=True;hub.apply_routes(routes)
    for sid in ['a','b']:
        d=tmp_path/sid;d.mkdir(exist_ok=True)
        hub.register_session(dict(id=sid,run_dir=str(d)))
    return hub


def submit(hub, eid, sid='a', seq='ACDEFGHIKLMNPQRSTVWY'*3):
    return hub.submit(eid,dict(campaign_id=sid+'.compute',kind='minibinder.compute',kind_version='1',
        spec=dict(candidate_id=eid,sequence=seq,target_construct_id='target-v1',round=1)))


def test_busy_external_gpu_keeps_job_queued_without_attempt(tmp_path):
    hub=make(tmp_path)
    try:
        submit(hub,'job')
        for _ in range(5):hub.tick()
        assert hub.get('job')['state']=='QUEUED'
        assert not hub.store.rows('SELECT * FROM attempts')
        hub.resources.inventory.free=99000
        for _ in range(10):hub.tick()
        assert hub.get('job')['state']=='SUCCEEDED'
        assert not hub.store.rows('SELECT * FROM hub_resource_leases')
    finally:hub.close()


def test_queue_and_protection_survive_restart(tmp_path):
    hub=make(tmp_path)
    submit(hub,'job');hub.tick();hub.close()
    hub=make(tmp_path)
    try:
        assert hub.get('job')['state']=='QUEUED'
        hub.resources.inventory.free=99000
        for _ in range(10):hub.tick()
        assert hub.get('job')['state']=='SUCCEEDED'
        assert len(hub.store.rows('SELECT * FROM attempts'))==1
    finally:hub.close()


def test_completed_cache_bypasses_gpu_admission(tmp_path):
    hub=make(tmp_path)
    try:
        hub.resources.inventory.free=99000
        submit(hub,'first')
        for _ in range(10):hub.tick()
        hub.resources.inventory.free=0
        submit(hub,'second','b')
        for _ in range(10):hub.tick()
        assert hub.get('second')['state']=='SUCCEEDED'
        assert hub.store.row('SELECT SUM(executions) n FROM hub_jobs')['n']==1
    finally:hub.close()


def test_drain_blocks_new_dispatch_but_keeps_queue(tmp_path):
    hub=make(tmp_path)
    try:
        hub.resources.inventory.free=99000
        hub.resources.paused.write_text('{}')
        submit(hub,'job');hub.tick()
        assert hub.get('job')['state']=='QUEUED'
        hub.resources.paused.unlink()
        for _ in range(10):hub.tick()
        assert hub.get('job')['state']=='SUCCEEDED'
    finally:hub.close()


def test_boltz_config_opens_shared_slots_and_drives_executor_cap(tmp_path):
    hub=make(tmp_path)
    try:
        hub.resources.category=lambda route:'boltz'
        cfg=hub.resources.config['pools']['boltz'];cfg.update(gpu_indices=[4],max_workers_per_gpu=2,host_memory_mib_per_worker=0)
        hub.resources.inventory.free=99000
        submit(hub,'a1','a');submit(hub,'a2','a',seq='A'*60);submit(hub,'b1','b',seq='C'*60)
        first=hub._next_queued('compute');assert first['experiment_id']=='a1'
        with hub.store.tx() as db:db.execute("UPDATE experiments SET state='RUNNING' WHERE experiment_id='a1'")
        second=hub._next_queued('compute');assert second['experiment_id']=='b1'
        with hub.store.tx() as db:db.execute("UPDATE experiments SET state='RUNNING' WHERE experiment_id='b1'")
        assert hub._next_queued('compute') is None
        assert hub.resources.last['waiting']['a2']=='waiting_worker_slot'
        leases=[json.loads(r['body']) for r in hub.store.rows('SELECT body FROM hub_resource_leases')]
        assert len(leases)==2 and all(not l['reservation']['exclusive'] for l in leases)
        assert hub.local_oracle.max_workers>=2
        assert hub.resources.snapshot()['metrics']
    finally:hub.close()


def test_missing_host_telemetry_does_not_launch_reserved_boltz(tmp_path):
    hub=make(tmp_path)
    try:
        hub.resources.category=lambda route:'boltz'
        hub.resources.config['pools']['boltz']['gpu_indices']=[4]
        hub.resources.inventory.free=99000
        submit(hub,'job');hub.tick()
        assert hub.get('job')['state']=='QUEUED'
        assert hub.resources.last['waiting']['job']=='host_telemetry_unavailable'
    finally:hub.close()


def test_launch_rechecks_memory_and_never_relaunches_recorded_worker(tmp_path):
    hub=make(tmp_path)
    try:
        hub.resources.category=lambda route:'boltz'
        hub.resources.config['pools']['boltz'].update(gpu_indices=[4],host_memory_mib_per_worker=0)
        hub.resources.inventory.free=99000
        submit(hub,'job');assert hub._next_queued('compute')['experiment_id']=='job'
        with hub.store.tx() as db:
            db.execute("UPDATE experiments SET state='RUNNING' WHERE experiment_id='job'")
            db.execute("UPDATE hub_bindings SET job_id='physical' WHERE experiment_id='job'")
        hub.resources.inventory.free=1000
        assert hub.resources.assignment('physical',tmp_path/'physical') is None
        assert hub.resources.last['waiting']['job']=='waiting_gpu_memory'
        hub.resources.inventory.free=99000
        assert hub.resources.assignment('physical',tmp_path/'physical')['gpu_index']==4
        hub.resources.started('physical',99999999)
        assert hub.resources.assignment('physical',tmp_path/'physical') is None
    finally:hub.close()


def test_process_memory_attribution_is_not_shared_by_two_leases(tmp_path):
    hub=make(tmp_path)
    try:
        body=dict(pool='boltz',worker_pid=10,worker_start_ticks='100',
                  reservation=dict(job_id='x',device='GPU-test',memory_mib=8000,cpu_threads=2))
        snapshot=dict(devices=[dict(uuid='GPU-test',processes=[dict(pid=11,memory_mib=4000)])],
                      host=dict(processes={10:dict(parent=1,group=10,start_ticks='100',rss_mib=100),
                                           11:dict(parent=10,group=10,start_ticks='101',rss_mib=1000)}))
        one=hub.resources._live_leases(snapshot,[body])[0]
        assert one.observed_memory_mib==4000 and one.observed_host_memory_mib==1100
        both=hub.resources._live_leases(snapshot,[body,body])
        assert all(l.observed_memory_mib==0 and l.observed_host_memory_mib==0 for l in both)
    finally:hub.close()
