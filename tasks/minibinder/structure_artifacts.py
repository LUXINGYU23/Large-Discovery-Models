"""Public, session-authorized structure descriptors; never resolve private oracle paths."""
import json
from argparse import Namespace
from pathlib import Path

from ldm_tts.engine.run_store import atomic_json_write
from tasks.minibinder.core.structure_scoring import score_pose


def file_ref(base, path):
    from .structure_provider import hash_file
    path = Path(path).resolve()
    return dict(ref=str(path.relative_to(Path(base).resolve())), sha256=hash_file(path))


def esm_descriptor(base, prediction, profile):
    return dict(model='esmfold2', model_version=profile['model_version'],
                target_chain='A', binder_chain='B', confidence_format='esmfold2_native',
                structure=file_ref(base, prediction / 'model.cif'),
                pae=file_ref(base, prediction / 'native-confidence.npz'))


def resolve_file(base, descriptor, field):
    from .structure_provider import hash_file
    record = descriptor.get(field)
    if not isinstance(record, dict) or not record.get('ref') or not record.get('sha256'):
        raise ValueError(f'structure_artifact/{field}: missing file reference or digest; register matching public artifacts')
    root = Path(base).resolve()
    relative = Path(record['ref'])
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'structure_artifact/{field}: missing or out-of-public-cache file')
    if hash_file(path) != record['sha256']:
        raise ValueError(f'structure_artifact/{field}: content changed; register the correct matching artifact')
    return path


def chains(descriptor):
    values = [descriptor.get(k) for k in ('target_chain', 'binder_chain')]
    if any(not isinstance(c, str) or not c or c.startswith('-') or ',' in c or any(x.isspace() for x in c) for c in values) or values[0] == values[1]:
        raise ValueError('structure_artifact: distinct target_chain and binder_chain are required')
    return values


def validate_sequences(structure, target, binder):
    from Bio.PDB import MMCIFParser
    from Bio.SeqUtils import seq1
    models = list(MMCIFParser(QUIET=True).get_structure('public', str(structure)).get_models())
    if len(models) != 1:
        raise ValueError('register one predicted conformer per structure ID')
    sequences = {c.id: ''.join(seq1(r.resname) for r in c if r.id[0] == ' ') for c in models[0]}
    if sequences != {'A': target, 'B': binder}:
        raise ValueError('public predicted chains do not match the requested target and binder')


def score_registered(attempt, base, descriptor, profile):
    target, binder = chains(descriptor)
    structure = resolve_file(base, descriptor, 'structure')
    pae = resolve_file(base, descriptor, 'pae')
    model = descriptor.get('model')
    plddt = resolve_file(base, descriptor, 'plddt') if model == 'boltz2' else None
    if descriptor.get('confidence_format') == 'esmfold2_native':
        from tasks.antibody.tools.complex_screening.esmfold2_pae import convert
        pae = convert(pae, structure, attempt / 'confidence.json')
    # The descriptor binds the confidence file and structure from the same producer.
    # Validate residue-level PAE dimensions before invoking the official scorer.
    validate_pae_shape(structure, pae, target, binder)
    report = score_pose(Namespace(structure=structure, pae=pae, plddt=plddt, model=model,
        model_version=descriptor.get('model_version'), target_chain=target, binder_chain=binder,
        pae_cutoff=profile['pae_cutoff'], distance_cutoff=profile['distance_cutoff'],
        ipsae_script=Path(profile['ipsae_script']), prodigy=None, dockq=None))
    atomic_json_write(attempt / 'scores.json', report)
    return dict(scores=report['scores'], report=str(attempt / 'scores.json'))


def validate_pae_shape(structure, pae, target, binder):
    import numpy as np
    from Bio.PDB import MMCIFParser, PDBParser
    parser = MMCIFParser(QUIET=True) if structure.suffix == '.cif' else PDBParser(QUIET=True)
    model = next(parser.get_structure('complex', str(structure)).get_models())
    if target not in model or binder not in model:
        raise ValueError('structure_artifact: requested chains are absent from the structure')
    n = sum('CA' in r for r in model.get_residues())
    if pae.suffix == '.npz':
        with np.load(pae, allow_pickle=False) as raw:
            matrix = np.asarray(raw['pae'])
    else:
        raw = json.loads(pae.read_text())
        if isinstance(raw, list):
            raw = raw[0]
        matrix = np.asarray(raw.get('pae', raw.get('predicted_aligned_error')))
    if matrix.shape != (n, n) or not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError(f'structure_artifact/pae: expected a finite nonnegative {n}x{n} matrix matching residue order')
