import socket
import pytest
from test_hub_resource_dispatch import make, submit
from ldm_tts.hub import resource_clients as clients


def make_runtime_hub(tmp_path, monkeypatch):
    hub = make(tmp_path)
    hub.resources.config['pools']['encoder'] = dict(gpu_indices='auto', memory_mib_per_worker=4096,
                                                    max_workers_per_gpu=1)
    monkeypatch.setattr(clients, 'identity', lambda pid: '123')
    return hub, dict(pid=9999, host=socket.gethostname(), start_ticks='123', pool='encoder', session_id='a')


def test_runtime_lease_wait_grant_idempotency_release(tmp_path, monkeypatch):
    hub, body = make_runtime_hub(tmp_path, monkeypatch)
    try:
        assert clients.request(hub.resources, 'runtime-a', body)['state'] == 'QUEUED'
        clients.request(hub.resources, 'runtime-a', body)
        hub.tick()
        assert clients.get(hub.resources, 'runtime-a')['state'] == 'QUEUED'
        hub.resources.inventory.free = 99000
        hub.tick()
        state = clients.get(hub.resources, 'runtime-a')
        assert state['state'] == 'RUNNING'
        assert state['assignment']['gpu_index'] == 4  # discovered, not fixed to GPU 0
        assert len(hub.store.rows('SELECT * FROM hub_resource_leases')) == 1
        with pytest.raises(ValueError, match='conflicting'):
            clients.request(hub.resources, 'runtime-a', dict(body, session_id='b'))
        clients.release(hub.resources, 'runtime-a')
        clients.release(hub.resources, 'runtime-a')
        assert not hub.store.rows('SELECT * FROM hub_resource_leases')
        assert not hub.store.rows('SELECT * FROM experiments')  # no fabricated C observations
    finally: hub.close()


def test_encoder_reservation_blocks_exclusive_design_and_reaps_dead_owner(tmp_path, monkeypatch):
    hub, body = make_runtime_hub(tmp_path, monkeypatch)
    try:
        hub.resources.inventory.free = 99000
        clients.request(hub.resources, 'runtime-a', body)
        hub.tick()
        submit(hub, 'design')
        hub.tick()
        assert hub.get('design')['state'] == 'QUEUED'
        monkeypatch.setattr(clients, 'identity', lambda pid: None)
        for _ in range(10): hub.tick()
        assert clients.get(hub.resources, 'runtime-a')['state'] == 'OWNER_EXITED'
        assert hub.get('design')['state'] == 'SUCCEEDED'
    finally: hub.close()


def test_no_devices_never_grants_cpu_and_wrong_host_rejected(tmp_path, monkeypatch):
    hub, body = make_runtime_hub(tmp_path, monkeypatch)
    try:
        with pytest.raises(ValueError, match='Hub host'):
            clients.request(hub.resources, 'runtime-a', dict(body, host='another-server'))
        clients.request(hub.resources, 'runtime-a', body)
        hub.resources.inventory.snapshot = lambda: dict(devices=[], stale=True, age_seconds=20)
        hub.tick()
        assert clients.get(hub.resources, 'runtime-a')['state'] == 'QUEUED'
    finally: hub.close()
