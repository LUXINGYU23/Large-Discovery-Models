"""Dynamic, discrete four-component kernel; raw features carry no observations.

IDs address an append-only sequence registry, never a sequence distance. Each
kernel owns a frozen ProtBERT transform. Registering a new sequence cannot change
the covariance of previously registered sequences.
"""
from collections import OrderedDict
import hashlib
import time
from pathlib import Path
import numpy as np
import torch
import gpytorch
from .boss_ssk import ALPHABET, order_features, BOSS_COMMIT
from .composite import ScaledProduct, IntegerPower
from .encoders import encoder, embed, REVISION, PROTBERT
from tasks.minibinder.core.protocol import canonical_sequence

NAME = 'gated_kmer_splitssk_hamming_protbert'
PARTS = ('kmer', 'splitssk05', 'hamming', 'protbert')
VERSION = 'dynamic-gated-four-v1'


class DynamicRepresentation:
    def __init__(self, name=NAME, features=None, model_cache=None, encoder_device='cpu', embedding_fn=None):
        self.name, self.features, self.families = name, dict(features or {}), {}
        self.dimension = 1
        self.cache, self.sequences, self.raw = {}, [], {}
        self.model_cache, self.device = model_cache, encoder_device
        self.embedding_fn = embedding_fn
        self.tokenizer = self.bert = None
        self.encoding_stats = dict(calls=0, sequences=0, elapsed_s=0., compute_s=0.)
        self.root = Path(model_cache) / 'ldm-sequence-features' / REVISION if model_cache else None
        if self.root: self.root.mkdir(parents=True, exist_ok=True)

    def hard(self, sequence, parent=None):
        sequence = canonical_sequence(sequence)
        if sequence not in self.cache:
            self.cache[sequence] = torch.tensor([len(self.sequences)], dtype=torch.float64)
            self.sequences.append(sequence)
        return self.cache[sequence]

    def __getstate__(self):
        state = self.__dict__.copy()
        # Worker processes share the persistent raw-feature cache, not a copy
        # of the 420M parameter encoder in every serialized decision context.
        state['bert'] = state['tokenizer'] = None
        return state

    def prepare(self):
        missing = []
        for s in self.sequences:
            if s in self.raw: continue
            path = self.root / (hashlib.sha256(s.encode()).hexdigest()+'.npz') if self.root else None
            if path and path.exists():
                with np.load(path, allow_pickle=False) as z:
                    self.raw[s] = {k: z[k] for k in z.files}
            else: missing.append(s)
        if missing:
            if self.embedding_fn is not None:
                embeddings = np.asarray(self.embedding_fn(missing))
            else:
                from .encoder_resources import device_lease
                started = time.monotonic()
                with device_lease(self.device) as device:
                    compute_start = time.monotonic()
                    try:
                        if device.startswith('cuda'):
                            torch.cuda.reset_peak_memory_stats(device)
                        if self.bert is None:
                            self.tokenizer, self.bert = encoder(self.model_cache, device)
                        else:
                            self.bert.to(device)
                        embeddings = embed(missing, self.tokenizer, self.bert, 8).double().numpy()
                        if device.startswith('cuda'):
                            self.encoding_stats['peak_allocated_mib'] = max(
                                self.encoding_stats.get('peak_allocated_mib', 0.),
                                torch.cuda.max_memory_allocated(device)/1048576)
                    finally:
                        if self.device == 'hub' and self.bert is not None:
                            self.bert.cpu()
                            torch.cuda.empty_cache()
                    self.encoding_stats['compute_s'] += time.monotonic()-compute_start
                self.encoding_stats['calls'] += 1
                self.encoding_stats['sequences'] += len(missing)
                self.encoding_stats['elapsed_s'] += time.monotonic()-started
            for s, bert in zip(missing, embeddings):
                codes = np.array([ALPHABET.index(a) for a in s])
                kmer = np.zeros(8400)
                for i in range(len(s)-1): kmer[codes[i]*20+codes[i+1]] += 1
                for i in range(len(s)-2): kmer[400+codes[i]*400+codes[i+1]*20+codes[i+2]] += 1
                kmer /= max(np.linalg.norm(kmer), 1e-30)
                record = dict(kmer=kmer, bert=bert)
                width = len(s)//4
                for j in range(4):
                    part = codes[j*width:(j+1)*width if j < 3 else len(s)]
                    for k, f in enumerate(order_features(part, .5)): record[f's{j}o{k}'] = f
                self.raw[s] = record
                if self.root:
                    import os, uuid
                    path = self.root / (hashlib.sha256(s.encode()).hexdigest()+'.npz')
                    temp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
                    with temp.open('wb') as handle: np.savez(handle, **record)
                    os.replace(temp, path)

    def kernel(self, power=1):
        self.prepare()
        context = np.array([self.raw[s]['bert'] for s in self.sequences])
        mean, scale = context.mean(0), context.std(0).clip(.01)
        normalized = (context-mean)/scale
        from scipy.spatial.distance import pdist
        distances = pdist(normalized, 'sqeuclidean')
        positive = distances[distances > 1e-12]
        median = float(np.median(positive)) if len(positive) else 1.
        kernel = ScaledProduct([DynamicPart(self, n, mean, scale, median) for n in PARTS], PARTS)
        return kernel if power == 1 else IntegerPower(kernel, power)

    def audit(self):
        return dict(version=VERSION, components=list(PARTS), encoder=PROTBERT,
                    encoder_revision=REVISION, boss_commit=BOSS_COMMIT, gap=.5, segments=4,
                    full_ssk=False, TK=False, sequence_count=len(self.sequences))


class DynamicPart(gpytorch.kernels.Kernel):
    def __init__(self, registry, name, mean, scale, median):
        super().__init__(active_dims=(0,))
        self.registry, self.name, self.memo = registry, name, OrderedDict()
        self.register_buffer('center', torch.as_tensor(mean, dtype=torch.float64))
        self.register_buffer('scale', torch.as_tensor(scale, dtype=torch.float64))
        self.register_buffer('median', torch.tensor(median, dtype=torch.float64))
        if name == 'splitssk05': self.raw_match = torch.nn.Parameter(torch.tensor(0., dtype=torch.float64))
        if name in ('hamming', 'protbert'): self.raw_bandwidth = torch.nn.Parameter(torch.tensor(0., dtype=torch.float64))

    def raw_cross(self, a, b):
        key = (tuple(a.tolist()), tuple(b.tolist()))
        if key in self.memo:
            self.memo.move_to_end(key)
            return self.memo[key]
        self.registry.prepare()
        left, right = [[self.registry.sequences[i] for i in ids.tolist()] for ids in (a, b)]
        def values(ss, field): return np.asarray([self.registry.raw[s][field] for s in ss])
        if self.name == 'splitssk05':
            cross = np.array([[values(left,f's{j}o{k}') @ values(right,f's{j}o{k}').T
                              for k in range(3)] for j in range(4)])
        elif self.name == 'kmer': cross = values(left,'kmer') @ values(right,'kmer').T
        elif self.name == 'protbert':
            from scipy.spatial.distance import cdist
            u = (values(left,'bert')-self.center.numpy())/self.scale.numpy()
            v = (values(right,'bert')-self.center.numpy())/self.scale.numpy()
            cross = cdist(u,v,'sqeuclidean')/float(self.median)
        else:
            cross = np.full((len(left),len(right)), np.inf)
            for length in set(map(len,left)) & set(map(len,right)):
                ai = [i for i,s in enumerate(left) if len(s)==length]
                bi = [i for i,s in enumerate(right) if len(s)==length]
                u,v = np.array([list(left[i]) for i in ai]), np.array([list(right[i]) for i in bi])
                cross[np.ix_(ai,bi)] = np.mean(u[:,None,:]!=v[None,:,:], axis=-1)
        result = torch.as_tensor(cross, dtype=torch.float64)
        self.memo[key] = result
        while len(self.memo)>8: self.memo.popitem(last=False)
        return result

    def forward(self, x1, x2, diag=False, **params):
        a,b = x1[...,0].long(), x2[...,0].long()
        ua,ia = torch.unique(a,return_inverse=True)
        ub,ib = torch.unique(b,return_inverse=True)
        raw = self.raw_cross(ua,ub)
        value = raw[...,ia,ib] if diag else raw[...,ia.unsqueeze(-1),ib.unsqueeze(-2)]
        if self.name == 'splitssk05':
            weights = self.raw_match.sigmoid()**(2*torch.arange(1,4,dtype=torch.float64))
            def diagonal(ids):
                ss = [self.registry.sequences[i] for i in ids.flatten().tolist()]
                d = np.array([[[(self.registry.raw[s][f's{j}o{k}']**2).sum() for s in ss]
                               for k in range(3)] for j in range(4)])
                return (torch.as_tensor(d)*weights[None,:,None]).sum(1).reshape(4,*ids.shape)
            da,db = diagonal(a),diagonal(b)
            # Keep the SSK segment axis separate from query batch axes. In
            # particular, an unbatched inducing set must broadcast *within*
            # each segment when compared with batched search candidates.
            batch_ndim = max(a.ndim, b.ndim) - 1
            da = da.reshape(4, *([1] * (batch_ndim - a.ndim + 1)), *a.shape)
            db = db.reshape(4, *([1] * (batch_ndim - b.ndim + 1)), *b.shape)
            numerator = (value*weights.reshape(1,3,*([1]*(value.ndim-2)))).sum(1)
            denominator = (da*db if diag else da.unsqueeze(-1)*db.unsqueeze(-2)).sqrt().clamp_min(1e-30)
            return (numerator/denominator).mean(0)
        if self.name in ('hamming','protbert'):
            bandwidth = torch.nn.functional.softplus(self.raw_bandwidth)+1e-4
            # Avoid inf/bandwidth gradients for unequal lengths.
            finite = value.isfinite()
            return torch.exp(-value.masked_fill(~finite,0).clamp_min(0)/(2*bandwidth.square()))*finite
        return value
