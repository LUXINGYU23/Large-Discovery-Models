"""Native backend entry points, executed in each model's isolated environment."""
import gzip
import json
import os
from pathlib import Path
import random
import subprocess
import sys


def run(argv, cwd=None):
    subprocess.run(list(map(str, argv)), cwd=cwd, check=True)


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding='utf-8')


def structure(path):
    from Bio.PDB import PDBParser, MMCIFParser
    path = Path(path)
    if path.suffix == '.gz':
        target = path.with_suffix('')
        target.write_bytes(gzip.decompress(path.read_bytes()))
        path = target
    parser = MMCIFParser(QUIET=True) if path.suffix == '.cif' else PDBParser(QUIET=True)
    return parser.get_structure('complex', str(path))[0]


def seq(chain):
    from Bio.SeqUtils import seq1
    return ''.join(seq1(r.resname) for r in chain if r.id[0] == ' ' and 'CA' in r)


def write_pdb(model, path):
    from Bio.PDB import PDBIO
    writer = PDBIO(); writer.set_structure(model); writer.save(str(path))


def normalize(source, output, target_sequence, length, *, binder_sequence=None, backbone_only=False, ca_only=False):
    from Bio.PDB import Model, Chain
    m = structure(source)
    target = [c for c in m if seq(c) == target_sequence]
    if len(target) != 1:
        raise ValueError('Generated structure must preserve exactly one task target chain')
    binders = [c for c in m if c.id != target[0].id and len(seq(c)) == length]
    if len(binders) != 1:
        raise ValueError(f'Expected one binder chain of {length} residues')
    result = Model.Model(0)
    mapping = []
    for old, new in [(target[0], 'A'), (binders[0], 'B')]:
        chain = Chain.Chain(new)
        for i, residue in enumerate(r for r in old if r.id[0] == ' ' and 'CA' in r):
            copied = residue.copy(); copied.detach_parent(); copied.id = (' ', i+1, ' ')
            if not all(atom in copied for atom in (('CA',) if ca_only else ('N', 'CA', 'C', 'O'))):
                raise ValueError(f'Missing backbone atom in {old.id}:{residue.id}')
            if new == 'B' and binder_sequence:
                from Bio.SeqUtils import seq3
                copied.resname = seq3(binder_sequence[i]).upper()
                for atom in list(copied):
                    if atom.name not in {'N', 'CA', 'C', 'O'}:
                        copied.detach_child(atom.id)
            chain.add(copied)
            mapping.append(dict(source_chain=old.id, source_residue=list(residue.id), chain=new, position=i+1))
        result.add(chain)
    path = output/'complex.pdb'; write_pdb(result, path)
    sequence = None if backbone_only else binder_sequence or seq(binders[0])
    if sequence is not None and (len(sequence) != length or set(sequence)-set('ACDEFGHIKLMNPQRSTVWY')):
        raise ValueError('Backend returned invalid binder sequence')
    return dict(structure_path=str(path), sequence=sequence, length=length, target_chain='A', binder_chain='B',
                backbone_atoms='CA' if ca_only else 'N,CA,C,O',
                residue_mapping=mapping, structure_kind='backbone_with_sequence' if binder_sequence else
                'backbone' if backbone_only else 'designed_complex')


def target(job, out):
    from Bio.PDB import Model, Chain
    p = job['profile']; m = structure(p['target_pdb']); c = m[p['target_chain']]
    result = Model.Model(0); chain = Chain.Chain('A')
    for i, residue in enumerate(r for r in c if r.id[0] == ' ' and 'CA' in r):
        copy = residue.copy(); copy.detach_parent(); copy.id = (' ', i+1, ' '); chain.add(copy)
    result.add(chain); path = out/'target.pdb'; write_pdb(result, path)
    return path, seq(chain)


def rfd3(job, out, pdb, sequence):
    p, a = job['profile'], job['input']
    native = out/'rfd3.json'
    dump(native, {'binder': {'input': str(pdb), 'contig': f'A1-{len(sequence)},/0,{a["length"]}'}})
    run([Path(p['python']).with_name('rfd3'), 'design', f'inputs={native}', f'out_dir={out/"native"}',
         f'ckpt_path={p["assets"]["checkpoint"]}', 'diffusion_batch_size=1', 'n_batches=1',
         f'seed={a["seed"]}', 'dump_trajectories=False', 'prevalidate_inputs=True',
         f'inference_sampler.num_timesteps={p["parameters"].get("steps",200)}'])
    files = sorted((out/'native').glob('*.cif.gz'))
    if len(files) != 1: raise ValueError('RFD3 did not return one structure')
    return normalize(files[0], out, sequence, a['length'], backbone_only=True)


def pxdesign(job, out, pdb, sequence):
    import yaml
    from tasks.antibody.tools.complex_screening.pxdesign import design
    p, a = job['profile'], job['input']; native = out/'pxdesign.yaml'
    native.write_text(yaml.safe_dump({'target': {'file': str(pdb), 'chains': {'A': 'all'}},
                                      'binder_length': a['length']}))
    record = design(native, out/'native', p['source_root'], Path(p['assets']['checkpoint']).parent,
                    p['parameters']['ccd_dir'], job['gpu'], a['seed'], p['parameters'].get('steps', 200))
    return normalize(out/'native'/record['structures'][0], out, sequence, a['length'], backbone_only=True)


def boltzgen(job, out, pdb, sequence):
    import importlib
    import yaml
    from pytorch_lightning import seed_everything
    p, a = job['profile'], job['input']; native = out/'boltzgen.yaml'
    native.write_text(yaml.safe_dump({'entities': [{'file': {'path': str(pdb), 'include': [{'chain': {'id': 'A'}}]}},
                                                  {'protein': {'id': 'B', 'sequence': str(a['length'])}}]}))
    # The native 0.3.2 CLI has no --seed. Seed each native stage explicitly.
    entry = importlib.import_module('boltzgen.resources.main')
    config = Path(entry.__file__).parent/'config'
    designs, inverse = out/'native', out/'inverse'
    common = ['trainer.devices=1', 'override.use_kernels=false',
              f'data.cfg.moldir={p["assets"]["molecules"]}']
    seed_everything(a['seed'], workers=True)
    entry.main(str(config/'design.yaml'), common + [f'output={designs}',
        f'data.cfg.output_dir={designs}', 'data.cfg.yaml_path='+json.dumps([str(native)]),
        'data.cfg.multiplicity=1', 'data.num_workers=0', 'diffusion_samples=1',
        f'checkpoint={p["assets"]["checkpoint"]}'])
    seed_everything(a['seed'], workers=True)
    entry.main(str(config/'inverse_fold.yaml'), common + [f'output={inverse}',
        f'data.design_dir={designs}', 'data.cfg.multiplicity=1', 'data.cfg.num_workers=0',
        'data.skip_existing=false', 'data.skip_existing_kind=inverse_fold',
        f'checkpoint={p["assets"]["inverse_checkpoint"]}'])
    files = sorted(inverse.glob('*.cif'))
    if len(files) != 1: raise ValueError('BoltzGen did not return one inverse-folded complex')
    return normalize(files[0], out, sequence, a['length'])


def rfdiffusion(job, out, pdb, sequence):
    p, a = job['profile'], job['input']
    run([p['python'], Path(p['source_root'])/'scripts/run_inference.py', f'inference.input_pdb={pdb}',
         f'inference.output_prefix={out/"native"}', 'inference.num_designs=1', 'inference.deterministic=True',
         f'inference.design_startnum={a["seed"]}', f'inference.ckpt_override_path={p["assets"]["checkpoint"]}',
         f'contigmap.contigs=[A1-{len(sequence)}/0 {a["length"]}-{a["length"]}]'], p['source_root'])
    return normalize(out/f'native_{a["seed"]}.pdb', out, sequence, a['length'], backbone_only=True)


def proteinmpnn(job, out, pdb, sequence):
    p, a, parent = job['profile'], job['input'], job['parent']
    source = Path(p['source_root']); inputs = out/'pdb'; inputs.mkdir()
    (inputs/'backbone.pdb').write_bytes(Path(parent['structure_path']).read_bytes())
    ca_only=parent.get('backbone_atoms')=='CA'
    checkpoint=p['assets']['ca_checkpoint' if ca_only else 'checkpoint']
    run([p['python'], source/'helper_scripts/parse_multiple_chains.py', '--input_path', inputs,
         '--output_path', out/'parsed.jsonl', *(['--ca_only'] if ca_only else [])])
    (out/'chains.jsonl').write_text(json.dumps({'backbone': [['B'], ['A']]})+'\n')
    (out/'fixed.jsonl').write_text(json.dumps({'backbone': {
        'A': list(range(1,len(sequence)+1)), 'B': a.get('fixed_positions', [])}})+'\n')
    cmd = [p['python'], source/'protein_mpnn_run.py', '--jsonl_path', out/'parsed.jsonl',
        '--chain_id_jsonl', out/'chains.jsonl', '--fixed_positions_jsonl', out/'fixed.jsonl',
        '--out_folder', out/'native', '--path_to_model_weights', Path(checkpoint).parent,
        '--model_name', Path(checkpoint).stem, '--num_seq_per_target', '1', '--batch_size', '1',
        '--seed', str(a['seed'] or 2**31), '--sampling_temp', str(a.get('temperature', .1))]
    if p['backend'] == 'solublempnn': cmd += ['--use_soluble_model']
    if ca_only:cmd += ['--ca_only']
    run(cmd)
    lines = (out/'native/seqs/backbone.fa').read_text().splitlines()
    results = [lines[i+1].strip() for i,l in enumerate(lines) if l.startswith('>') and 'sample=' in l]
    if len(results) != 1: raise ValueError('ProteinMPNN did not return one sequence')
    designed = results[0]
    for i in a.get('fixed_positions', []):
        if designed[i-1] != parent['sequence'][i-1]: raise ValueError(f'Fixed position B{i} changed')
    return normalize(parent['structure_path'], out, sequence, parent['length'], binder_sequence=designed,ca_only=ca_only)


def solublecaliby(job, out, pdb, sequence):
    from caliby import load_model, make_constraints
    p, a, parent = job['profile'], job['input'], job['parent']
    source = out/'backbone.pdb'; source.write_bytes(Path(parent['structure_path']).read_bytes())
    fixed = ','.join([f'A1-{len(sequence)}', *[f'B{i}' for i in a.get('fixed_positions', [])]])
    constraints = make_constraints({'backbone': {'fixed_pos_seq': fixed}})
    model = load_model(p['assets']['checkpoint'], device='cuda:0')
    result = model.sample([str(source)], num_seqs_per_pdb=1, out_dir=str(out/'native'),
                           pos_constraint_df=constraints, temperature=a.get('temperature', .1), num_workers=0)
    normalized = normalize(result['out_pdb'][0], out, sequence, parent['length'])
    for position in a.get('fixed_positions', []):
        if normalized['sequence'][position-1] != parent['sequence'][position-1]:
            raise ValueError(f'Fixed position B{position} changed')
    return normalized


def main():
    job = json.loads(Path(sys.argv[1]).read_text()); out = Path(job['output'])
    random.seed(job['input']['seed'])
    import numpy as np
    np.random.seed(job['input']['seed'])
    import torch
    torch.manual_seed(job['input']['seed'])
    pdb, sequence = target(job, out)
    backend = job['profile']['backend']
    functions = {'rfd3': rfd3, 'pxdesign': pxdesign, 'boltzgen': boltzgen, 'rfdiffusion': rfdiffusion,
                 'proteinmpnn': proteinmpnn, 'solublempnn': proteinmpnn, 'solublecaliby': solublecaliby}
    if backend not in functions:
        from . import advanced
        functions.update(genie3=advanced.genie3, freebindcraft=advanced.freebindcraft,
                         proteina_complexa=advanced.proteina_complexa)
    result = functions[backend](job, out, pdb, sequence)
    # Native subprocesses have their own allocator; this is not a device-wide peak.
    result['worker_process_gpu_reserved_bytes'] = torch.cuda.max_memory_reserved() if torch.cuda.is_available() else None
    dump(out/'result.json', result)


if __name__ == '__main__':
    main()
