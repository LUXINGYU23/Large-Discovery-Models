"""Native generation protocols for the separately installed design models.

These entry points generate structures; they do not call the task's assay oracle.
Installation profiles pin weights, source versions and native protocol settings.
"""
import json
import os
from pathlib import Path

from .worker import dump, normalize, run, seq, structure


def genie3(job, out, pdb, sequence):
    import yaml
    p, a = job['profile'], job['input']
    dataset = out/'dataset'; (dataset/'problems').mkdir(parents=True)
    # No invented binding site: an empty interface mask conditions on the target
    # backbone. Operators can install a documented hotspot protocol separately.
    sites = p['parameters'].get('hotspots', [])
    dump(dataset/'problems/task.json', dict(key='task', name=p['target'],
        target_pdb_filepath=str(pdb), target_chain_and_residues=[f'A1-{len(sequence)}'],
        target_interface_residues={'extended': sites, 'hotspot': sites},
        binder_min_length=a['length'], binder_max_length=a['length']))
    config = dict(experiment=dict(name='task', seed=a['seed']),
        paths=dict(rootdir=str(out/'native'), dataset=str(dataset)),
        generation=dict(base=dict(checkpoint=p['assets']['checkpoint'], config=p['assets']['model_config']),
            dataset=dict(source='target', selections='task', n_sample=1),
            sampler=dict(sampler=dict(direction_scale=0.0))))
    path=out/'genie3.yaml'; path.write_text(yaml.safe_dump(config))
    run([Path(p['python']).with_name('genie3'), 'generate', '--config', path,
         '--num-devices', '1', '--verbose', '--log-dir', out/'logs'], p['source_root'])
    files = sorted((out/'native').rglob('pdbs/*.pdb'))
    if len(files) != 1:
        raise ValueError(f'Genie3 expected one generated structure, got {len(files)}')
    # Native residue names are placeholders: Genie3 generates coordinates, not
    # a designed mature sequence, even if those names happen to be standard AAs.
    return normalize(files[0], out, sequence, a['length'], backbone_only=True, ca_only=True)


def freebindcraft(job, out, pdb, sequence):
    p, a = job['profile'], job['input']; source=Path(p['source_root'])
    settings = dict(design_path=str(out/'native'), binder_name='task', starting_pdb=str(pdb),
        chains='A', target_hotspot_residues=','.join(map(str,p['parameters'].get('hotspots',[]))),
        lengths=[a['length'],a['length']], number_of_final_designs=1)
    advanced=json.loads(Path(p['assets']['advanced_config']).read_text())
    advanced.update(af_params_dir=p['parameters']['af_params_dir'],
                    save_design_animations=False, save_design_trajectory_plots=False)
    dump(out/'settings.json', settings); dump(out/'advanced.json', advanced)
    run([p['python'], source/'bindcraft.py', '--settings', out/'settings.json',
         '--advanced',out/'advanced.json', '--filters', p['assets']['filters'],
         '--backend','openmm', '--no-pyrosetta','--no-auto-multi-gpu',
         '--max-attempts', str(p['parameters'].get('max_attempts',1)), '--seed',str(a['seed']),
         '--no-plots','--no-animations'], source)
    # Rejected trajectories are not silently promoted to accepted designs.
    files=sorted((out/'native'/'Accepted').glob('*.pdb'))
    if not files:
        raise ValueError('FreeBindCraft produced no design passing its configured filters within the attempt limit')
    return normalize(files[0], out, sequence, a['length'])


def proteina_complexa(job, out, pdb, sequence):
    import yaml
    p, a = job['profile'], job['input']; source=Path(p['source_root'])
    # Native atomistic co-design, one sample without AF2 reward-guided search.
    # The selected protocol is explicit in the profile/cache, not an affinity score.
    task=dict(source='task',target_filename='target',target_path=str(pdb),
              target_input=f'A1-{len(sequence)}',hotspot_residues=p['parameters'].get('hotspots',[]),
              binder_length=[a['length'],a['length']],pdb_id=None)
    native=dict(defaults=['/pipeline/binder/binder_generate@generation','_self_'],
        run_name='task',root_path=str(out/'native'),seed=a['seed'],gen_njobs=1,job_id=0,ncpus_=p['cpu_threads'],
        ckpt_path=str(Path(p['assets']['checkpoint']).parent),ckpt_name=Path(p['assets']['checkpoint']).name,
        autoencoder_ckpt_path=p['assets']['autoencoder'],
        generation=dict(task_name='task',target_dict_cfg={'task':task},
            dataloader=dict(batch_size=1,dataset=dict(nres=dict(low=a['length'],high=a['length'],nsamples=1))),
            search=dict(algorithm='single-pass'),reward_model=None,refinement=dict(algorithm=None)))
    # Hydra defaults resolve against the installed upstream config directory.
    native['hydra']={'searchpath':['file://'+str(source/'configs')]}
    path=out/'complexa.yaml';path.write_text(yaml.safe_dump(native))
    old=os.environ.get('DATA_PATH');os.environ['DATA_PATH']=str(out)
    try:
        # Upstream skips setup()/seeding when root_path is supplied. Seed the
        # actual inference process, not only this parent worker.
        entry = ('import sys,runpy; from lightning import seed_everything; '
                 'seed_everything(int(sys.argv.pop(1)),workers=True); '
                 'runpy.run_module("proteinfoundation.generate",run_name="__main__")')
        run([p['python'],'-c',entry,str(a['seed']),'--config-path',out,'--config-name','complexa'],out)
    finally:
        if old is None:os.environ.pop('DATA_PATH',None)
        else:os.environ['DATA_PATH']=old
    files=[path for path in sorted((out/'native').rglob('*.pdb'))
           if any(seq(chain)==sequence for chain in structure(path))]
    if len(files)!=1:raise ValueError(f'Complexa expected one generated complex, got {len(files)}')
    return normalize(files[0],out,sequence,a['length'])
