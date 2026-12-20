"""AntBO-style discrete multistart neighborhood search; no oracle calls."""
import torch
from .domain import legal_lengths, random_sequences, mutate, metadata

def discrete_search(acquisition, representation, seeds, *, seed, blocked=(), lengths=None, **unused):
    """Bounded AntBO-style hill climb: 64 global + <=192 local proposals total."""
    import numpy as np
    rng = np.random.default_rng(seed)
    if lengths is not None and tuple(lengths) != tuple(legal_lengths()):
        raise ValueError('fixed length grids are retired; search uses the full task sequence domain')
    blocked = set(blocked)
    candidates = list(dict.fromkeys(seeds))
    candidates.extend(random_sequences(rng, 64))
    values = {}
    def score(sequences):
        todo = [s for s in dict.fromkeys(sequences) if s not in values]
        # Encode the complete proposal batch once, before smaller GP query chunks.
        # This changes neither candidates nor acquisition values.
        if hasattr(representation, 'prepare'):
            for s in todo: representation.hard(s)
            representation.prepare()
        with torch.no_grad():
            for start in range(0,len(todo),16):
                part = todo[start:start+16]
                x = torch.stack([representation.hard(s) for s in part])
                y = acquisition(x[:,None]).reshape(-1)
                if not y.isfinite().all(): raise ArithmeticError('nonfinite discrete acquisition')
                values.update(zip(part,y.tolist()))
    score(candidates)
    ranked = sorted(values,key=lambda s:-values[s])
    parents = []
    for s in ranked:
        # No invented alignment: choose diverse starts by explicit raw similarity.
        if all(len(s)!=len(p) or sum(a==b for a,b in zip(s,p))/len(s)<.85 for p in parents):
            parents.append(s)
        if len(parents)==4: break
    local_count=0
    length_changes=0
    for step in range(3):
        next_parents=[]
        for parent in parents:
            neighbours=[]
            for _ in range(16):
                child,edits=mutate(parent,rng,return_operations=True)
                length_changes += len(child) != len(parent)
                representation.hard(child,parent=parent if all(e=='substitute' for e in edits) else None)
                neighbours.append(child);local_count+=1
            score(neighbours)
            next_parents.append(max([parent,*neighbours],key=lambda s:values[s]))
        parents=next_parents
    ranking=sorted([(s,v) for s,v in values.items() if s not in blocked],key=lambda row:-row[1])
    if not ranking: raise RuntimeError('no eligible discrete candidate')
    return ranking,[dict(optimizer='discrete_local',domain=metadata(),global_proposals=64,local_proposals=local_count,
                         length_changing_proposals=length_changes,
                         evaluated_sequences=len(values),steps=3,hard_value=ranking[0][1])]


def search(acquisition, representation, seeds, *, optimizer='discrete_local', **kwargs):
    if optimizer == 'discrete_local':
        return discrete_search(acquisition,representation,seeds,**kwargs)
    raise ValueError('retired/unsupported optimizer: use discrete_local; model fitting is unchanged')
