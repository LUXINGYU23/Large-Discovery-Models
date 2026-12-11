"""Frozen ProtBERT and registered sequence kernel adapters."""
import gpytorch
import torch
from tasks.minibinder.bo.modeling.features import SequenceFeatures
from tasks.minibinder.bo.modeling.kernels import SequenceKernel
DTYPE = torch.float64
KERNELS = ("kmer", "subsequence", "kmer_tk", "protbert_rbf", "protbert_matern52")
PROTBERT = "Rostlab/prot_bert"
REVISION = "7a894481acdc12202f0a415dd567f6cfdb698908"
class PanelKernel(gpytorch.kernels.Kernel):
    """Index immutable registered features by panel ID; IDs carry no metric."""

    def __init__(self, table, metric=None):
        super().__init__(active_dims=(0,))
        self.register_buffer("table", torch.as_tensor(table, dtype=DTYPE))
        self.metric = metric

    def forward(self, x1, x2, diag=False, **params):
        left, right = x1[..., 0].long(), x2[..., 0].long()
        if self.metric is not None:
            return self.metric(self.table[left], self.table[right], diag=diag)
        if diag:
            return self.table[left, right]
        return self.table[left.unsqueeze(-1), right.unsqueeze(-2)]


def build_kernel(name, rows, vectors=None, *, features=None):
    if name not in KERNELS:
        raise ValueError(f"unknown sequence kernel {name}")
    if name.startswith("protbert_"):
        if vectors is None or len(vectors) != len(rows):
            raise ValueError("expected one frozen ProtBERT vector per sequence")
        metric = (gpytorch.kernels.RBFKernel() if name == "protbert_rbf"
                  else gpytorch.kernels.MaternKernel(nu=2.5))
        metric = metric.double()
        # Initialize on first-round features only; ELBO learns the lengthscale.
        n = sum(r.round == 1 for r in rows)
        metric.lengthscale = torch.pdist(vectors[:n].double()).median().clamp_min(1e-5) if n > 1 else 1.
        return PanelKernel(vectors, metric)
    sequences = [row.sequence for row in rows]
    if features is None:
        features = {r.sequence: SequenceFeatures(scaffold_id=r.family, alignment=r.sequence) for r in rows}
    gram = SequenceKernel(name, features).matrix(sequences, sequences)
    return PanelKernel(gram)


def encoder(cache_dir, device):
    from transformers import BertModel, BertTokenizer

    kwargs = dict(cache_dir=cache_dir, revision=REVISION)
    tokenizer = BertTokenizer.from_pretrained(PROTBERT, do_lower_case=False, **kwargs)
    model = BertModel.from_pretrained(PROTBERT, add_pooling_layer=False, **kwargs).to(device).eval()
    model.requires_grad_(False)
    return tokenizer, model


@torch.inference_mode()
def embed(sequences, tokenizer, model, batch_size):
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    vectors = []
    for start in range(0, len(sequences), batch_size):
        batch = [sequences[i] for i in order[start:start + batch_size]]
        tokens = tokenizer([" ".join(s) for s in batch], return_special_tokens_mask=True,
                           padding=True, return_tensors="pt").to(model.device)
        mask = tokens.pop("special_tokens_mask").eq(0) & tokens["attention_mask"].bool()
        if mask.sum(1).tolist() != list(map(len, batch)):
            raise ValueError("ProtBERT tokenizer failed to preserve residue count")
        residues = model(**tokens).last_hidden_state
        vectors.append(((residues * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)).cpu())
    return torch.cat(vectors)[torch.argsort(torch.tensor(order))]
