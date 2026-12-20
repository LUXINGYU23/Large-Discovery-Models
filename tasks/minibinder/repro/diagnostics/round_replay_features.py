"""Receipt-identity-only representations, fixed across all node ablations."""
import json
from pathlib import Path
import numpy as np
import torch

from tasks.minibinder.bo.modeling.encoders import encoder, embed, PROTBERT, REVISION
from tasks.minibinder.repro.diagnostics.kernel_benchmark import boss_features, SequenceKernel, save
from types import SimpleNamespace


def prepare_features(root, cache, model_cache=None, threads=4):
    root, cache = Path(root), Path(cache)
    manifest = json.loads((root/'manifest.json').read_text())
    previous = json.loads((cache/'feature-manifest.json').read_text())
    if previous['model'] != PROTBERT or previous['revision'] != REVISION:
        raise ValueError('frozen encoder revision mismatch')
    old_sequences = json.loads((cache/'dataset.json').read_text())['sequences']
    old_index = {s:i for i,s in enumerate(old_sequences)}
    old_vectors = np.load(cache/'protbert.npy', mmap_mode='r')
    vector_cache = dict(zip(old_sequences, old_vectors))
    extra = root/'extra-embeddings.npz'
    if extra.exists():
        with np.load(extra) as d:
            vector_cache.update(zip(d['sequences'].tolist(),d['vectors']))
    ss = sorted({s for e in manifest['episodes'] for s in e['sequences']})
    missing = [s for s in ss if s not in vector_cache]
    torch.set_num_threads(threads)
    if missing:
        tokenizer, model = encoder(model_cache, 'cpu')
        for start in range(0,len(missing),32):
            batch = missing[start:start+32]
            vector_cache.update(zip(batch,embed(batch,tokenizer,model,8).numpy()))
            fresh = [s for s in ss if s not in old_index and s in vector_cache]
            np.savez_compressed(extra, sequences=fresh, vectors=np.array([vector_cache[s] for s in fresh]))
            print('embedding',min(start+32,len(missing)),'/',len(missing),flush=True)
        del model
    done = set()
    for ep in manifest['episodes']:
        key = ep['context_hash']; folder = root/'features'/key
        if key in done or (folder/'ready.json').exists():
            continue
        folder.mkdir(parents=True,exist_ok=True); seq = ep['sequences']
        save(folder/'dataset.json',dict(sequences=seq))
        matrices = {}
        for name,sizes in [('kmer',(2,3)),('k2',(2,)),('k3',(3,)),('gap',(2,3))]:
            kernel = SequenceKernel('subsequence' if name=='gap' else 'kmer',{},kmer_sizes=sizes)
            matrices[name] = kernel.matrix(seq,seq)
        alphabet = 'ACDEFGHIKLMNPQRSTVWY'
        matrices['composition_features'] = np.array([[s.count(a)/len(s) for a in alphabet]+[len(s)/100] for s in seq])
        np.savez_compressed(folder/'features.npz',**matrices)
        np.save(folder/'protbert.npy',np.array([vector_cache[s] for s in seq]))
        if all(s in old_index for s in seq):
            ids = np.array([old_index[s] for s in seq])
            for name in ('ssk05','ssk09','splitssk05','splitssk09'):
                matrix = np.load(cache/(name+'.npy'),mmap_mode='r')
                np.save(folder/(name+'.npy'),matrix[:,:,ids[:,None],ids[None,:]])
        # Computes only missing SSK files, plus the positional Hamming blocks.
        boss_features(SimpleNamespace(output=folder))
        save(folder/'ready.json',dict(context_hash=key, model=PROTBERT, revision=REVISION,
             representation_scope='all pre-freeze history identities plus frozen test identities; no labels', n=len(seq)))
        done.add(key)
        print('features',ep['session'],ep['round'],len(seq),flush=True)
