"""CPU-only acceptance on ONE existing public ESMFold2 pose; never submits to Hub."""
import argparse
import json
import shutil
import time
from pathlib import Path
from unittest.mock import patch

from Bio.PDB import MMCIFParser
from Bio.SeqUtils import seq1
from tasks.minibinder import structure_provider as provider


def run(profile_path, public_cache, output):
    if output.exists():
        raise ValueError('acceptance output must be a fresh isolated directory')
    raw = json.loads(profile_path.read_text())
    p, assets = provider.load_profile(profile_path, raw['target'])
    selected = None
    # Only public ESMFold2 cache is inspected. No assay database or oracle files.
    for marker in sorted((public_cache/'esmfold2').glob('*/completed.json')):
        record = json.loads(marker.read_text())
        prediction = Path(record['value'])
        if not prediction.resolve().is_relative_to(public_cache.resolve()):
            continue
        model = next(MMCIFParser(QUIET=True).get_structure('pose', str(prediction/'model.cif')).get_models())
        sequences = {c.id: ''.join(seq1(r.resname) for r in c if r.id[0]==' ') for c in model}
        if sequences.get('A') != p['target_sequence'] or not sequences.get('B'):
            continue
        spec = dict(candidate_id='cached-acceptance', sequence=sequences['B'], round=1, target_construct_id=p['target'])
        if provider.fold_identity(spec, p, assets) == marker.parent.name:
            selected = marker, record, prediction, spec
            break
    if selected is None:
        raise ValueError('no cached public pose matches the installed ESMFold2 protocol; no folding was attempted')
    marker, record, original, spec = selected
    base = output/'public'; destination = base/'esmfold2'/marker.parent.name/'fixture'
    destination.mkdir(parents=True)
    for name in ('model.cif', 'native-confidence.npz', 'run.json'):
        shutil.copyfile(original/name, destination/name)
    (destination.parent/'completed.json').write_text(json.dumps({**record, 'value':str(destination)}))
    def route(operation, backend, unit):
        row = dict(evaluation=operation, provider=backend, result_unit=unit, target=p['target'],
            delivery='automatic', feedback_source='external', config=dict(profile=str(profile_path)))
        provider.validate_route(row)
        return row
    started = time.monotonic()
    with patch.object(provider, 'run_prediction', side_effect=AssertionError('GPU folding is forbidden in acceptance')):
        folded = provider.evaluate(base, spec, route('compute.structure','local.structure','structure'))
        registered = dict(spec, structure_id=folded['structure_id'])
        outputs = {}
        for name, operation, backend, unit in [('affinity','compute.affinity_prediction','local.prodigy','M'),
                                              ('ipsae','compute.ipsae','local.ipsae_tool','ipSAE')]:
            r = route(operation, backend, unit)
            r.update(structure_artifact=folded['structure_artifact'], structure_executions=folded['physical_executions'])
            outputs[name] = provider.evaluate(base, registered, r)
            assert 'compute_score' not in outputs[name]
        r = route('compute.score','local.esmfold2_prodigy','pKd')
        outputs['formal'] = provider.evaluate(base, spec, r)
        outputs['retry'] = provider.evaluate(base, spec, r)
    formal, repeated = outputs['formal'], outputs['retry']
    assert formal['compute_score'] == repeated['compute_score']
    assert formal['affinity_prediction'] == outputs['affinity']['affinity_prediction']
    assert formal['physical_executions'] == repeated['physical_executions']
    assert set(formal['reused_stages']) == {'esmfold2','prodigy'}
    result = dict(status='passed', seconds=time.monotonic()-started, structure_id=folded['structure_id'],
        source_public_structure=str(original/'model.cif'), score_protocol=formal['score_protocol'],
        compute_score=formal['compute_score'], unit=formal['unit'], affinity=formal['affinity_prediction'],
        ipsae=outputs['ipsae']['interface_scores'], hub_requests=0, gpu_predictions=0,
        hidden_oracle_reads=0, cache_reuse_verified=True, outputs=outputs)
    (output/'acceptance.json').write_text(json.dumps(result, indent=2))
    return {k:v for k,v in result.items() if k not in {'outputs', 'ipsae'}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--public-cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.profile, args.public_cache, args.out), indent=2))


if __name__ == '__main__':
    main()
