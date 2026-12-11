"""Sequence representations with discrete local search by default.

The historical differentiable L-BFGS-B relaxation remains an explicit option.
Only canonical hard sequences are ranked for submission; neither optimizer
calls an evaluation service.
"""

from itertools import combinations
import math

import gpytorch
import torch
from botorch.acquisition import AcquisitionFunction
from botorch.optim import optimize_acqf

from .features import SequenceFeatures
from .protocol import AMINO_ACIDS, canonical_sequence
from ..repro.synthetic_mf.kernel_comparison import encoder
from ..repro.synthetic_mf.numeric_information_gp import DTYPE, inputs

ALPHABET = "".join(sorted(AMINO_ACIDS))


class SequenceRepresentation:
    def __init__(self, name, features=None, model_cache=None, encoder_device="cpu"):
        self.name = name
        self.features = dict(features or {})
        self.families = {}
        self.cache = {}
        self.bert = None
        self.width = max([100, *(len(f.alignment) for f in self.features.values() if f.alignment)])
        if name.startswith("protbert_"):
            self.tokenizer, self.bert = encoder(model_cache, encoder_device)
            self.dimension = self.bert.config.hidden_size
        else:
            self.dimension = 20 ** 2 + 20 ** 3

    def probabilities(self, sequence):
        ids = torch.tensor([ALPHABET.index(a) for a in canonical_sequence(sequence)])
        return torch.nn.functional.one_hot(ids, 20).to(DTYPE)

    def encode(self, probabilities, template=None):
        """Expected word counts define the relaxation and agree with hard counts."""
        p = probabilities
        length = p.shape[-2]
        if self.bert is not None:
            embedding = self.bert.get_input_embeddings()
            device, dtype = embedding.weight.device, embedding.weight.dtype
            ids = self.tokenizer.convert_tokens_to_ids(list(ALPHABET))
            residues = p.to(device=device, dtype=dtype) @ embedding.weight[ids]
            batch = residues.shape[:-2]
            cls = embedding.weight[self.tokenizer.cls_token_id].expand(*batch, 1, -1)
            sep = embedding.weight[self.tokenizer.sep_token_id].expand(*batch, 1, -1)
            tokens = torch.cat((cls, residues, sep), dim=-2)
            flat = tokens.reshape(-1, length + 2, tokens.shape[-1])
            hidden = self.bert(inputs_embeds=flat).last_hidden_state[:, 1:-1].mean(1)
            global_vector = hidden.reshape(*batch, -1).to(device=p.device, dtype=DTYPE)
        else:
            words = []
            for size in (2, 3):
                offsets = [(tuple(range(1, size)), 1.)]
                if self.name == "subsequence":
                    offsets = [(offset, .5 ** (offset[-1] + 1 - size))
                               for offset in combinations(range(1, 6), size - 1)]
                count = None
                for offset, weight in offsets:
                    stop = length - offset[-1]
                    if size == 2:
                        term = torch.einsum("...ia,...ib->...ab", p[..., :stop, :], p[..., offset[0]:offset[0]+stop, :])
                    else:
                        term = torch.einsum("...ia,...ib,...ic->...abc", p[..., :stop, :],
                                            p[..., offset[0]:offset[0]+stop, :], p[..., offset[1]:offset[1]+stop, :])
                    term = term.flatten(-size) * weight
                    count = term if count is None else count + term
                words.append(count)
            global_vector = torch.cat(words, -1)
            global_vector = torch.nn.functional.normalize(global_vector, dim=-1)
        feature = self.features.get(template)
        family = -1
        positions = p.new_zeros(*p.shape[:-2], self.width, 21)
        alignment_width = 1
        if feature is not None and feature.scaffold_id is not None:
            if len(feature.alignment.replace("-", "")) != length:
                raise ValueError("restart length disagrees with explicit alignment")
            family = self.families.setdefault(feature.scaffold_id, len(self.families))
            columns = [i for i, a in enumerate(feature.alignment) if a != "-"]
            gaps = [i for i, a in enumerate(feature.alignment) if a == "-"]
            positions[..., columns, :20] = p
            positions[..., gaps, 20] = 1
            alignment_width = len(feature.alignment)
        metadata = p.new_tensor([alignment_width, family]).expand(*p.shape[:-2], 2)
        return torch.cat((global_vector, positions.flatten(-2), metadata), -1)

    def hard(self, sequence, parent=None):
        sequence = canonical_sequence(sequence)
        if sequence not in self.cache:
            if (parent in self.features and self.features[parent].alignment is not None
                    and sequence not in self.features and len(sequence) == len(parent)):
                source = self.features[parent]
                residues = iter(sequence)
                alignment = "".join("-" if a == "-" else next(residues) for a in source.alignment)
                self.features[sequence] = SequenceFeatures(scaffold_id=source.scaffold_id, alignment=alignment)
            with torch.no_grad():
                self.cache[sequence] = self.encode(self.probabilities(sequence), sequence).detach()
        return self.cache[sequence]


class SequenceCovariance(gpytorch.kernels.Kernel):
    def __init__(self, representation, power=1):
        self.has_lengthscale = representation.name == "kmer_tk"
        super().__init__()
        self.dimension = representation.dimension
        self.name = representation.name
        self.power = power
        self.metric = None
        if self.has_lengthscale:
            self.initialize(lengthscale=1.)
        if self.name.startswith("protbert_"):
            self.metric = (gpytorch.kernels.RBFKernel() if self.name == "protbert_rbf"
                           else gpytorch.kernels.MaternKernel(nu=2.5)).double()

    def forward(self, x1, x2, diag=False, **params):
        d = self.dimension
        if self.metric is not None:
            global_part = self.metric(x1[..., :d], x2[..., :d], diag=diag)
            return global_part ** self.power
        if diag:
            global_part = (x1[..., :d] * x2[..., :d]).sum(-1)
        else:
            global_part = x1[..., :d] @ x2[..., :d].transpose(-1, -2)
        if self.name != "kmer_tk":
            return global_part ** self.power
        # The final column is the observation channel, preceding columns are
        # alignment width and family. Unaligned sequences have family -1.
        a, b = x1[..., d:-3], x2[..., d:-3]
        if diag:
            matches = (a * b).sum(-1)
            width = x1[..., -3]
            same = (x1[..., -2] == x2[..., -2]) & (x1[..., -2] >= 0)
        else:
            matches = a @ b.transpose(-1, -2)
            width = x1[..., -3].unsqueeze(-1)
            same = (x1[..., -2].unsqueeze(-1) == x2[..., -2].unsqueeze(-2)) & (x1[..., -2].unsqueeze(-1) >= 0)
        return (global_part + .5 * same * torch.exp(-(1 - matches / width) / self.lengthscale.squeeze())) ** self.power


class RelaxedAcquisition(AcquisitionFunction):
    def __init__(self, acquisition, representation, template, length):
        super().__init__(acquisition.model)
        self.acquisition, self.representation = acquisition, representation
        self.template, self.length = template, length

    def forward(self, X):
        p = X.reshape(*X.shape[:-1], self.length, 20).softmax(-1)
        encoded = self.representation.encode(p, self.template)
        return self.acquisition(encoded)


def relaxed_search(acquisition, representation, seeds, *, seed, restarts=4, maxiter=30, blocked=(), lengths=(40, 60, 80, 100)):
    """Multi-start L-BFGS-B followed by hard evaluation; no oracle calls here."""
    rng = torch.Generator().manual_seed(seed)
    blocked = set(blocked)
    candidates = dict.fromkeys(seeds)
    starts = list(seeds)
    if not starts:
        raise ValueError("sequence search needs initial sequences")
    permutation = torch.randperm(len(starts), generator=rng).tolist()
    templates = [starts[i] for i in permutation[:max(1, restarts // 2)]]
    # Enumerate a configurable set of lengths and randomly rotate through it.
    for j in range(restarts - len(templates)):
        length = lengths[(seed + j) % len(lengths)]
        templates.append("".join(ALPHABET[i] for i in torch.randint(20, (length,), generator=rng)))
    diagnostics = []
    for template in templates:
        length = len(template)
        p = representation.probabilities(template)
        start = (p * 4 - 2 + torch.randn(p.shape, generator=rng, dtype=DTYPE) * .5).flatten()[None, None]
        relaxed = RelaxedAcquisition(acquisition, representation, template, length)
        bounds = torch.stack((torch.full((length * 20,), -6., dtype=DTYPE), torch.full((length * 20,), 6., dtype=DTYPE)))
        solution, value = optimize_acqf(relaxed, bounds=bounds, q=1, num_restarts=1,
                                       raw_samples=None, batch_initial_conditions=start,
                                       options={"method": "L-BFGS-B", "maxiter": maxiter, "batch_limit": 1})
        sequence = "".join(ALPHABET[i] for i in solution.reshape(length, 20).argmax(-1))
        representation.hard(sequence, parent=template)
        candidates[sequence] = None
        # Retain the hard start too, so a failed relaxation cannot erase it.
        representation.hard(template)
        candidates[template] = None
        diagnostics.append({"length": length, "relaxed_value": float(value.detach()), "decoded": sequence})
    eligible = [seq for seq in candidates if seq not in blocked]
    if not eligible:
        raise RuntimeError("search returned no unmeasured legal sequence")
    with torch.no_grad():
        vectors = torch.stack([representation.hard(seq) for seq in eligible])
        values = torch.cat([acquisition(batch[:, None]) for batch in vectors.split(8)])
    if not values.isfinite().all():
        raise ArithmeticError("nonfinite decoded acquisition")
    order = values.argsort(descending=True, stable=True).tolist()
    ranking = [(eligible[i], float(values[i])) for i in order]
    hard_values = dict(ranking)
    for row in diagnostics:
        row["hard_value"] = hard_values.get(row["decoded"])
    return ranking, diagnostics


class WetAcquisition(AcquisitionFunction):
    def __init__(self, information, channel, *, final=False, pending=(), final_policy='mean',
                 hit_pkd=7., pessimistic_quantile=.1):
        super().__init__(information.model)
        self.information, self.channel, self.final = information, channel, final
        self.pending = list(pending)
        self.final_policy = final_policy
        self.hit_pkd = hit_pkd
        self.pessimistic_quantile = pessimistic_quantile
        self.target_sd = getattr(information.model, 'target_sd', .2)
        if final_policy not in ('mean', 'hit_probability', 'pessimistic_hit'):
            raise ValueError('unknown final policy')
        if not 0 < pessimistic_quantile < .5 or not math.isfinite(hit_pkd):
            raise ValueError('invalid final policy parameters')

    def moments(self, X):
        query = inputs(X, self.channel, vector=True)
        pending = [] if self.final and self.final_policy == 'hit_probability' else self.pending
        if pending:
            sites = torch.stack([p[0] for p in pending])
            extra = inputs(sites, self.channel, vector=True).expand(*X.shape[:-2], -1, -1)
            mu, cov = self.information.joint(torch.cat((query, extra), -2))
            noise = X.new_tensor([p[1] for p in pending])
            cross = cov[..., :1, 1:]
            variance = cov[..., 0, 0] - (cross @ torch.linalg.solve(
                cov[..., 1:, 1:] + torch.diag(noise), cross.transpose(-1, -2)))[..., 0, 0]
            mean = mu[..., 0]
            if self.final and self.final_policy == 'pessimistic_hit':
                values = X.new_tensor([p[2] for p in pending])
                mean = mean + (cross @ torch.linalg.solve(
                    cov[..., 1:, 1:] + torch.diag(noise), (values-mu[..., 1:]).unsqueeze(-1)))[..., 0, 0]
        else:
            mu, cov = self.information.joint(query)
            mean, variance = mu[..., 0], cov[..., 0, 0]
        return mean, variance.clamp_min(0)

    def forward(self, X):
        mean, variance = self.moments(X)
        if self.channel == 1:
            return torch.special.ndtr(mean / (1 + variance.clamp_min(0)).sqrt())
        if self.final and self.final_policy != 'mean':
            return torch.special.ndtr((mean-self.hit_pkd)/variance.clamp_min(1e-12).sqrt())
        return mean if self.final else mean + variance.clamp_min(1e-12).sqrt()

    def selection_record(self, vector):
        """Raw predictions remain distinct from the temporary fantasy posterior."""
        from statistics import NormalDist
        with torch.no_grad():
            mean, variance = self.moments(vector[None, None])
            original, cov = self.information.joint(inputs(vector[None], self.channel, vector=True))
            raw_var = cov[0, 0].clamp_min(0)
            row = dict(policy=self.final_policy, mean=float(mean[0]), sd=float(variance[0].sqrt()),
                       hit_probability=float(torch.special.ndtr((mean[0]-self.hit_pkd)/variance[0].clamp_min(1e-12).sqrt())),
                       original_mean=float(original[0]), original_sd=float(raw_var.sqrt()),
                       original_hit_probability=float(torch.special.ndtr((original[0]-self.hit_pkd)/raw_var.clamp_min(1e-12).sqrt())),
                       hit_pkd=self.hit_pkd, fantasy_value=None)
            if self.final_policy == 'pessimistic_hit':
                row['fantasy_value'] = float(mean[0]+NormalDist().inv_cdf(self.pessimistic_quantile)*
                                             (variance[0]+self.target_sd**2).sqrt())
            return row

    def fantasy(self, vector):
        if self.final and self.final_policy == 'pessimistic_hit':
            return (vector, self.target_sd**2, self.selection_record(vector)['fantasy_value'])
        return (vector, self.fantasy_noise(vector))

    def fantasy_noise(self, vector):
        if self.channel != 1:
            return .25 ** 2
        with torch.no_grad():
            mean, _ = self.information.joint(inputs(vector[None], self.channel, vector=True))
            p = torch.special.ndtr(mean[0]).clamp(1e-8, 1 - 1e-8)
            phi2 = torch.exp(-mean[0].square()) / (2 * math.pi)
            return float((p * (1 - p) / phi2.clamp_min(1e-12)).clamp_min(1e-8))


def discrete_search(acquisition, representation, seeds, *, seed, blocked=(), lengths=(40,60,80,100), **unused):
    """Bounded AntBO-style hill climb: 64 global + <=192 local proposals total."""
    import numpy as np
    rng = np.random.default_rng(seed)
    blocked = set(blocked)
    candidates = list(dict.fromkeys(seeds))
    for i in range(64):
        candidates.append(''.join(rng.choice(list(ALPHABET), lengths[i % len(lengths)])))
    values = {}
    def score(sequences):
        todo = [s for s in dict.fromkeys(sequences) if s not in values]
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
    for step in range(3):
        next_parents=[]
        for parent in parents:
            neighbours=[]
            for _ in range(16):
                chars=list(parent)
                for pos in rng.choice(len(chars),size=int(rng.integers(1,3)),replace=False):
                    chars[pos]=str(rng.choice([a for a in ALPHABET if a!=chars[pos]]))
                child=''.join(chars); representation.hard(child,parent=parent)
                neighbours.append(child);local_count+=1
            score(neighbours)
            next_parents.append(max([parent,*neighbours],key=lambda s:values[s]))
        parents=next_parents
    ranking=sorted([(s,v) for s,v in values.items() if s not in blocked],key=lambda row:-row[1])
    if not ranking: raise RuntimeError('no eligible discrete candidate')
    return ranking,[dict(optimizer='discrete_local',global_proposals=64,local_proposals=local_count,
                         evaluated_sequences=len(values),steps=3,hard_value=ranking[0][1])]


def search(acquisition, representation, seeds, *, optimizer='discrete_local', **kwargs):
    if optimizer == 'discrete_local':
        return discrete_search(acquisition,representation,seeds,**kwargs)
    if optimizer == 'relaxed_lbfgs':
        return relaxed_search(acquisition,representation,seeds,**kwargs)
    raise ValueError('unknown sequence acquisition optimizer')
