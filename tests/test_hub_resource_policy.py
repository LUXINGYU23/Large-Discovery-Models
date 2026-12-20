from ldm_tts.hub.resource_policy import Job, Device, Lease, select
import pytest


def job(name, session='a', order=0, **kw):
    return Job(name, session, kw.pop('pool', 'design'), kw.pop('submitted', 0), order,
               kw.pop('devices', ('gpu4',)), kw.pop('memory_mib', 8), **kw)


def schedule(jobs, leases=(), state=None, now=0, devices=None, **kw):
    return select(jobs, devices or [Device('gpu4', 100, 100)], leases, state or {},
                  now=now, telemetry_at=kw.pop('telemetry_at', now),
                  gpu_margin_mib=kw.pop('gpu_margin_mib',0), host_free_mib=1000, **kw)


def test_round_robin_not_batch_monopoly():
    jobs = [job('a1'), job('a2', order=1), job('b1', session='b', order=2)]
    first = schedule(jobs)
    assert first['job_id'] == 'a1'
    second = schedule(jobs[1:], state=first['state'])
    assert second['job_id'] == 'b1'


def test_same_session_fifo_and_idle_capacity():
    jobs = [job('later', order=1), job('first')]
    assert schedule(jobs)['job_id'] == 'first'
    assert schedule(jobs[:1])['job_id'] == 'later'


def test_waiting_does_not_count_polling_as_bypass():
    j = job('big', memory_mib=90)
    result = schedule([j], devices=[Device('gpu4', 100, 10)])
    for _ in range(10):
        result = schedule([j], state=result['state'], devices=[Device('gpu4', 100, 10)])
    assert result['state']['bypasses']['big'] == 0
    assert result['job_id'] is None


def test_three_bypasses_reserve_gpu_until_large_job_fits():
    big = job('big', memory_mib=90)
    lease = Lease('running', 'gpu4', 20, 2, observed_memory_mib=20)
    state = {}
    for i in range(3):
        result = schedule([big, job('small', order=i+1)], [lease], state,
                          devices=[Device('gpu4', 100, 80)])
        assert result['job_id'] == 'small'
        state = result['state']
    result = schedule([big, job('small', order=4)], [lease], state,
                      devices=[Device('gpu4', 100, 80)])
    assert result['job_id'] is None
    assert result['state']['protection']['design']['job_id'] == 'big'
    assert schedule([big, job('small', order=4)], state=result['state'])['job_id'] == 'big'


def test_protected_gpu_does_not_block_other_pool():
    big = job('big', memory_mib=90)
    cpu = job('cpu', pool='cpu', devices=(), submitted=299)
    result = schedule([big, cpu], now=300, devices=[Device('gpu4', 100, 5)])
    assert result['job_id'] == 'cpu'


def test_cpu_only_can_run_with_stale_gpu_telemetry():
    result = schedule([job('gpu'), job('cpu', devices=(), pool='cpu')], now=20, telemetry_at=0)
    assert result['job_id'] == 'cpu'
    assert result['waiting']['gpu'] == 'telemetry_stale'


def test_reservation_not_double_counted_and_unstarted_reserved():
    measured = Lease('running', 'gpu4', 40, 2, observed_memory_mib=40)
    assert schedule([job('next', memory_mib=50)], [measured], devices=[Device('gpu4', 100, 60)])['job_id'] == 'next'
    unstarted = Lease('starting', 'gpu4', 40, 2)
    assert schedule([job('next', memory_mib=70)], [unstarted])['job_id'] is None


def test_exclusive_and_fraction_guard():
    j = job('unmeasured', exclusive=True, minimum_free_fraction=.9)
    assert schedule([j], devices=[Device('gpu4', 100, 89)])['job_id'] is None
    assert schedule([j])['reservation']['memory_mib'] == 90
    assert schedule([j], [Lease('other', 'gpu4', 1, 2)])['job_id'] is None


def test_unschedulable_job_does_not_hold_queue():
    result = schedule([job('oversized', memory_mib=101), job('normal', order=1)], now=500)
    assert result['job_id'] == 'normal'
    assert result['waiting']['oversized'] == 'unschedulable_gpu_request'


def test_json_restart_preserves_fairness_and_bypasses():
    import json
    a, b = job('a'), job('b', session='b')
    result = schedule([a,b])
    restored = json.loads(json.dumps(result['state']))
    assert schedule([a,b], state=restored)['job_id'] == 'b'


def test_invalid_resources_fail_explicitly():
    with pytest.raises(ValueError):
        job('bad', memory_mib=-1)
    with pytest.raises(ValueError):
        schedule([job('a'),job('a')])


def test_cpu_admission_is_atomic_with_gpu():
    result = schedule([job('a')], [Lease('running', None, 0, 32)])
    assert result['reservation'] is None
    assert result['waiting']['a'] == 'waiting_cpu'


def test_external_gpu_block_does_not_reserve_all_cpus():
    blocked = job('big', memory_mib=90, cpu_threads=32)
    cpu = job('cpu', devices=(), pool='cpu', submitted=299)
    assert schedule([blocked,cpu], now=300, devices=[Device('gpu4',100,1)])['job_id'] == 'cpu'


def test_protection_device_does_not_bounce_with_telemetry():
    big = job('big', devices=('gpu4','gpu2'), memory_mib=90)
    first = schedule([big], now=300, devices=[Device('gpu4',100,20),Device('gpu2',100,10)])
    second = schedule([big], state=first['state'], now=301,
                      devices=[Device('gpu4',100,10),Device('gpu2',100,20)])
    assert second['state']['protection']['design']['device'] == 'gpu4'


def test_inventory_failure_does_not_refresh_sample_age():
    from ldm_tts.hub.resource_telemetry import Inventory
    now = [0]
    calls = []
    def query():
        calls.append(1)
        if len(calls) > 1:
            raise OSError('GPU unavailable')
        return [{'uuid':'GPU-a'}]
    inventory = Inventory(query=query, clock=lambda:now[0])
    assert not inventory.snapshot()['stale']
    now[0] = 1
    inventory.snapshot()
    assert len(calls) == 1
    now[0] = 11
    assert inventory.snapshot()['stale']
    assert inventory.snapshot()['age_seconds'] == 11


def test_nvidia_parser_rejects_unknown_memory(monkeypatch):
    from types import SimpleNamespace
    from ldm_tts.hub import resource_telemetry as t
    monkeypatch.setattr(t.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout='0, GPU-a, 100, N/A, 0'))
    with pytest.raises(ValueError):
        t.query_nvidia()


def test_long_arrival_stream_serves_all_sessions():
    state = {}
    served = []
    jobs = [job('large', session='large', memory_mib=90)]
    leases = [Lease('busy','gpu4',20,2,observed_memory_mib=20)]
    for step in range(30):
        jobs.append(job(f'small{step}', session='small', order=step+1, submitted=step))
        result = schedule(jobs, leases if step < 5 else [], state, now=step,
                          devices=[Device('gpu4',100,80 if step < 5 else 100)])
        state = result['state']
        if result['job_id']:
            served.append(result['job_id'])
            jobs = [j for j in jobs if j.id != result['job_id']]
    assert 'large' in served
    assert served.index('large') <= 3


def test_all_old_batches_still_round_robin_across_sessions():
    jobs = [job(f'{sid}{i}', session=sid, order=i, submitted=offset,
                max_workers_per_device=1, pool='boltz')
            for sid,offset in [('a',0),('b',20),('c',40)] for i in range(4)]
    state, served = {}, []
    for step in range(12):
        result = schedule(jobs,state=state,now=1000+step)
        chosen=result['job_id']; served.append(chosen[0]);state=result['state']
        jobs=[j for j in jobs if j.id != chosen]
    assert served == list('abc'*4)


def test_worker_slots_do_not_create_age_protection():
    jobs=[job('a1',session='a',pool='boltz',max_workers_per_device=1),
          job('b1',session='b',pool='boltz',max_workers_per_device=1)]
    lease=Lease('a0','gpu4',8,2,pool='boltz',observed_memory_mib=8)
    result=schedule(jobs,[lease],dict(last_sessions={'boltz':'a'}),now=1000)
    assert not result['state']['protection']
    assert set(result['waiting'].values()) == {'waiting_worker_slot'}
    after=schedule(jobs,state=result['state'],now=1001)
    assert after['job_id']=='b1'


def test_shared_gpu_worker_limit_and_memory_are_independent():
    leases=[Lease(str(i),'gpu4',8,2,pool='boltz',observed_memory_mib=4) for i in range(4)]
    j=job('next',pool='boltz',max_workers_per_device=4)
    assert schedule([j],leases,devices=[Device('gpu4',100,84)])['waiting']['next']=='waiting_worker_slot'
    j=job('next',pool='boltz',max_workers_per_device=8,gpu_margin_mib=8,gpu_margin_fraction=.1)
    assert schedule([j],leases,devices=[Device('gpu4',100,84)])['job_id']=='next'
    assert schedule([j],leases,devices=[Device('gpu4',100,30)])['job_id'] is None


def test_host_reservation_subtracts_only_unmaterialized_memory():
    lease=Lease('active',None,0,2,host_memory_mib=800,observed_host_memory_mib=600)
    assert schedule([job('next',host_memory_mib=700)],[lease])['job_id']=='next'
    assert schedule([job('next',host_memory_mib=900)],[lease])['waiting']['next']=='waiting_host_memory'


def test_gpu_process_group_attribution_and_pid_reuse():
    from ldm_tts.hub.resource_telemetry import owned_processes
    table={10:dict(parent=1,group=10,start_ticks='100',rss_mib=10),
           11:dict(parent=10,group=10,start_ticks='101',rss_mib=20),
           12:dict(parent=11,group=12,start_ticks='102',rss_mib=30),
           20:dict(parent=1,group=20,start_ticks='100',rss_mib=100)}
    lease=dict(worker_pid=10,worker_start_ticks='100')
    assert owned_processes(lease,table)=={10,11,12}
    table[10]['start_ticks']='200'
    assert owned_processes(lease,table)==set()
    del table[10]
    assert owned_processes(lease,table)=={11,12}
    assert owned_processes(dict(worker_pid=10),table)==set()


def test_pool_specific_headroom_does_not_disable_exclusive_design():
    design=job('design',exclusive=True,minimum_free_fraction=.9)
    assert schedule([design],devices=[Device('gpu4',100,99)],gpu_margin_mib=2)['job_id']=='design'
    boltz=job('boltz',pool='boltz',memory_mib=8,gpu_margin_mib=8,gpu_margin_fraction=.1)
    assert schedule([boltz],devices=[Device('gpu4',100,17)])['job_id'] is None
