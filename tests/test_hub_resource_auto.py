import pytest
from ldm_tts.hub.resource_config import default_config,eligible_indices
from tests.test_hub_resource_dispatch import make,submit


@pytest.mark.parametrize('indices', [[0], [1,3], list(range(8)), [12,25,40]])
def test_no_assumed_device_count_or_number(indices):
    cfg=default_config()
    snapshot={'devices':[dict(index=i,free_mib=1000+i) for i in indices]}
    assert eligible_indices(cfg,cfg['pools']['design'],snapshot)==sorted(indices,reverse=True)
    cfg['excluded_gpu_indices']=[indices[-1]]
    assert indices[-1] not in eligible_indices(cfg,cfg['pools']['design'],snapshot)


def test_queued_job_moves_to_new_idle_gpu(tmp_path):
    hub=make(tmp_path)
    try:
        hub.resources.config['pools']['design']['gpu_indices']='auto'
        hub.resources.config['excluded_gpu_indices']=[]
        submit(hub,'queued');hub.tick()
        assert hub.get('queued')['state']=='QUEUED'
        class NewInventory:
            def snapshot(self):
                return dict(devices=[dict(index=4,uuid='busy',total_mib=100000,free_mib=1000),
                                     dict(index=0,uuid='idle',total_mib=100000,free_mib=99000)],
                            age_seconds=0,stale=False)
        hub.resources.inventory=NewInventory()
        assert hub._next_queued('compute')['experiment_id']=='queued'
        assert hub.resources.last['reservation']['device']=='idle'
    finally:hub.close()


def test_no_gpu_does_not_become_cpu_job(tmp_path):
    hub=make(tmp_path)
    try:
        hub.resources.config['pools']['design']['gpu_indices']='auto'
        hub.resources.inventory.snapshot=lambda:dict(devices=[],age_seconds=0,stale=False)
        submit(hub,'queued');hub.tick()
        assert hub.get('queued')['state']=='QUEUED'
        assert hub.resources.last['waiting']['queued']=='no_compatible_gpu'
        hub.resources.category=lambda route:'cpu'
        for _ in range(5):hub.tick()
        assert hub.get('queued')['state']=='SUCCEEDED'
    finally:hub.close()


def test_nonresident_fold_can_run_on_discovered_device(tmp_path):
    hub=make(tmp_path)
    try:
        hub.resources.category=lambda route:'fold'
        hub.resources.config['pools']['fold']=default_config()['pools']['fold']
        hub.resources.inventory.free=99000
        submit(hub,'fold');assert hub._next_queued('compute')['experiment_id']=='fold'
        assert hub.resources.last['reservation']['device']=='GPU-test'
        assert hub.resources.last['reservation']['memory_mib']==14336
    finally:hub.close()


def test_cli_defaults_to_automatic_resources(tmp_path,monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from ldm_tts.hub import __main__ as cli,server
    captured={}
    @contextmanager
    def fake_running(path,**kwargs):
        captured.update(kwargs)
        yield SimpleNamespace(health=lambda:{}),SimpleNamespace(url='test',public_origin=None)
    monkeypatch.setattr(server,'running',fake_running)
    monkeypatch.setattr(cli.threading,'Event',lambda:SimpleNamespace(wait=lambda:None,set=lambda:None))
    monkeypatch.setattr(cli.signal,'signal',lambda *a:None)
    assert cli.main(['serve','--data-dir',str(tmp_path/'hub'),'--credential','test'])==0
    assert captured['compute_workers'] is None
    cfg=captured['resource_config']
    assert cfg['excluded_gpu_indices']==[]
    assert all(cfg['pools'][p]['gpu_indices']=='auto' for p in ('design','fold','boltz'))
