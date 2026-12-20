import json
from copy import deepcopy
from types import SimpleNamespace
import pytest
from tasks.minibinder.bo.runtime.feedback import StructureFeedback
from tasks.minibinder.core.schedule import Schedule, FAST, AFFINITY

@pytest.mark.parametrize('provider', ['mock.prodigy','mock.boltz_prodigy_worst','mock.boltz_prodigy_weighted'])
def test_private_protocol_pair(tmp_path, provider):
    fp='public' if provider=='mock.prodigy' else 'private'
    routes=[dict(evaluation=e,target='target',provider=p,delivery='automatic',config=dict(fingerprint=f,seed=42)) for e,p,f in [('compute.score','local.ipsae','public'),(FAST,provider,fp),(AFFINITY,provider,fp)]]
    class Client:
        def request(self,*args):return dict(routes=deepcopy(routes),mock_enabled=True)
    candidates=tmp_path/'initial.json';candidates.write_text(json.dumps([dict(candidate_id='a',sequence='A'*40,round=1)]))
    args=SimpleNamespace(out_dir=tmp_path,candidates=candidates,features=None,bo_search='dynamic',target_construct='target',seed=42)
    schedule=Schedule(((FAST,32),(AFFINITY,32)))
    assert len(StructureFeedback(args,schedule,Client()).rows)==1
    routes[-1]['config']['fingerprint']='mismatch'
    with pytest.raises(ValueError,match='private scoring protocol'):StructureFeedback(args,schedule,Client())
    routes[-2]['config']['fingerprint']='mismatch'
    if provider=='mock.prodigy':
        with pytest.raises(ValueError,match='public structure protocol'):StructureFeedback(args,schedule,Client())

def test_repeated_backend_flags_keep_all_tools():
    import argparse
    from tasks.minibinder.bo.config import add_arguments
    parser=argparse.ArgumentParser();add_arguments(parser)
    args=parser.parse_args(['--protein-design-backends','rfd3','--protein-design-backends','proteinmpnn'])
    assert args.protein_design_backends==['rfd3','proteinmpnn']
