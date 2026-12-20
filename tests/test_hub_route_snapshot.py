from ldm_tts.hub.server import running
from ldm_tts.hub.service import preset
from tasks.minibinder.hub_adapter import COMPUTE


def test_session_route_snapshot_survives_global_update(tmp_path):
    with running(tmp_path/'hub',compute_workers=1) as (hub,server):
        initial=hub.apply_routes({**preset('mock'),'mock_enabled':True})['version']
        root=tmp_path/'run';root.mkdir()
        hub.register_session(dict(id='pinned',run_dir=str(root),config=dict(routing_version=initial)))
        new={**preset('mock'),'mock_enabled':True}
        for row in new['routes']: row['config']['seed']=99
        hub.apply_routes(new)
        spec=dict(target_construct_id='test',evaluation='compute.score')
        old=hub.resolve_route(COMPUTE,spec,initial)
        latest=hub.resolve_route(COMPUTE,spec)
        assert old['config']['seed']==42
        assert latest['config']['seed']==99
        assert hub.session('pinned')['config']['routing_version']==initial
