"""Hard sequence representations and kernels for variable-length sequence search."""
from itertools import combinations
import gpytorch
import torch
from tasks.minibinder.bo.modeling.features import SequenceFeatures
from tasks.minibinder.core.protocol import AMINO_ACIDS, canonical_sequence
from tasks.minibinder.bo.modeling.encoders import encoder
from tasks.minibinder.bo.modeling.gp import DTYPE
ALPHABET = "".join(sorted(AMINO_ACIDS))
class SequenceRepresentation:
    def __new__(cls, name, features=None, model_cache=None, encoder_device="cpu"):
        from .dynamic_gated import NAME, DynamicRepresentation
        if name == NAME:
            return DynamicRepresentation(name, features, model_cache, encoder_device)
        return super().__new__(cls)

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
    def __new__(cls, representation, power=1):
        from .dynamic_gated import NAME
        if representation.name == NAME:
            return representation.kernel(power)
        return super().__new__(cls)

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
