"""BOSS SSK, exact explicit features for orders 1..3, and split approximation.

Reference: Moss et al., NeurIPS 2020, and henrymoss/BOSS commit
f19eaf7231ed007cce9e12fba0f7f936eb48cfdb, NPStringKernel.

We use the official code's gap-count convention:
phi_u(s)=match**len(u) * sum gap**(span-len(u)). Its D[i,j] is
gap**(j-i-1), so adjacent matches have no gap penalty. The paper prints a
span-based exponent; these parameter conventions must not be interchanged.
No bounded-gap truncation is used. Explicit features are exact at order <=3.
The match decay is learned; gap decay is a declared outer-grid parameter.
"""
import numpy as np
try:
    from numba import njit
except ImportError:
    def njit(**kwargs):
        return lambda fn: fn
import gpytorch
import torch

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
BOSS_COMMIT = "f19eaf7231ed007cce9e12fba0f7f936eb48cfdb"


@njit(cache=True)
def order_features(ids, gap):
    # Prefix states include the cost of skipped positions since their last
    # match. Append before decaying, so adjacent matches have exponent zero.
    state1=np.zeros(20); state2=np.zeros((20,20))
    phi1=np.zeros(20); phi2=np.zeros((20,20)); phi3=np.zeros((20,20,20))
    for a in ids:
        phi3[:,:,a] += state2
        state2 *= gap
        phi2[:,a] += state1
        state2[:,a] += state1
        state1 *= gap
        state1[a] += 1.
        phi1[a] += 1.
    return phi1, phi2.ravel(), phi3.ravel()


def gram_orders(sequences, gap=.5, splits=1):
    """Raw per-segment/per-order Grams, before match weights and normalization.

    BOSS splits equal-length strings with floor(L/m) and puts the remainder in
    the last segment. For variable length use each string's own L, rather than
    upstream splitter's first-row L, to guarantee input-order invariance.
    """
    if not 0 < gap <= 1 or splits < 1 or any(len(s)<splits for s in sequences):
        raise ValueError("invalid gap or segment count")
    result=[]
    for segment in range(splits):
        features=[[],[],[]]
        for s in sequences:
            size=len(s)//splits
            part=s[segment*size:(segment+1)*size if segment<splits-1 else len(s)]
            phi=order_features(np.array([ALPHABET.index(a) for a in part]),gap)
            for k in range(3):features[k].append(phi[k])
        result.append([np.asarray(f)@np.asarray(f).T for f in features])
    return np.array(result)


class BossPanelKernel(gpytorch.kernels.Kernel):
    """Shared match decay across orders and segments, as in BOSS.

    The normalized split kernel is the mean of normalized segment kernels,
    equivalent to the official normalized-per-segment sum after unit-diagonal
    normalization. Independent order weights are intentionally not learned.
    """
    def __init__(self, grams, gap):
        super().__init__(active_dims=(0,))
        self.register_buffer("grams",torch.as_tensor(grams,dtype=torch.float64))
        self.raw_match=torch.nn.Parameter(torch.tensor(0.,dtype=torch.float64))
        self.gap=float(gap)

    def forward(self,x1,x2,diag=False,**params):
        a,b=x1[...,0].long(),x2[...,0].long()
        match=self.raw_match.sigmoid()
        weights=match**(2*torch.arange(1,4,dtype=match.dtype,device=match.device))
        # Select before combining: avoid materializing N x N at every GP call.
        cross=(self.grams[:,:,a,b] if diag else self.grams[:,:,a.unsqueeze(-1),b.unsqueeze(-2)])
        shape=(1,3)+((1,)*a.ndim if diag else (1,)*(a.ndim+1))
        cross=(cross*weights.reshape(shape)).sum(1)
        da=(self.grams[:,:,a,a]*weights.reshape((1,3)+(1,)*a.ndim)).sum(1)
        db=(self.grams[:,:,b,b]*weights.reshape((1,3)+(1,)*b.ndim)).sum(1)
        denominator=(da*db).sqrt() if diag else (da.unsqueeze(-1)*db.unsqueeze(-2)).sqrt()
        return (cross/denominator.clamp_min(1e-30)).mean(0)

    def hyperparameters_record(self):
        return dict(order=3,match_decay=float(self.raw_match.sigmoid().detach()),gap_decay=self.gap,
                    splits=int(self.grams.shape[0]),reference_commit=BOSS_COMMIT)
