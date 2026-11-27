"""X-conditional InfoNCE and the spectral penalty.

  L = - sum_i log  exp(s_ii/tau) / ( exp(s_ii/tau) + sum_{j!=i} kappa_ij exp(s_ij/tau) )
  s_ij = <g(z_i), h(w_j)>   (cosine, embeddings L2-normalised)
  kappa_ij = exp(-||x_i - x_j||^2 / (2 sigma^2)),  sigma = median pairwise distance in the batch

kappa up-weights negatives whose X is similar, so the encoders can only win by
resolving variation that X does NOT explain -- U's trace.  kappa_ij = 1 gives plain
InfoNCE (ablation `xcond=False`).

Spectral penalty: residualise g(Z), h(W) on X within the batch, form the conditional
cross-covariance C = R_z^T R_w / n  (d x d), and penalise an uneven singular spectrum
(variance of log singular values).  It pushes information into MANY directions so
sigma_min(C) stays away from 0 (relevance / completeness, s5-5).  `spectral=False`
drops it.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def knn_kernel(x: torch.Tensor, frac: float = 0.1, floor: float = 0.05) -> torch.Tensor:
    """Rank-based covariate kernel: kappa_ij = 1 if j is among the k = ceil(frac*(n-1)) nearest
    X-neighbours of i (and symmetrically), `floor` otherwise.  Scale-free in p_x: in high
    dimension all pairwise Gaussian distances concentrate, so ANY distance-bandwidth RBF
    becomes near-uniform (q95/q05 = 1.7 at p_x = 40 even with a 10th-percentile bandwidth),
    which silently disables the X-conditioning.  Ranks do not concentrate."""
    n = x.shape[0]
    d2 = torch.cdist(x, x) ** 2
    d2 = d2 + torch.eye(n, device=x.device, dtype=x.dtype) * 1e9       # never pick yourself
    k = max(1, int(math.ceil(float(frac) * (n - 1))))
    nn_idx = torch.topk(d2, k, dim=1, largest=False).indices
    mask = torch.zeros_like(d2, dtype=torch.bool).scatter_(1, nn_idx, True)
    mask = mask | mask.t()
    return torch.where(mask, torch.ones_like(d2), torch.full_like(d2, float(floor)))


def covariate_kernel(x: torch.Tensor, bandwidth: float | None = None, quantile: float = 0.1,
                     kind: str = "knn", floor: float = 0.05) -> torch.Tensor:
    if kind == "knn":
        return knn_kernel(x, frac=quantile, floor=floor)
    """kappa_ij = exp(-d2_ij / (2 bw2)).  bw2 = the `quantile` of the off-diagonal squared
    distances (NOT the median): with standardized X, d2 ~ 2*chi2_p and the median makes kappa
    nearly uniform (q95/q05 = 1.5 at p_x = 40), which silently disables the X-conditioning.
    A low quantile keeps only the X-nearest negatives at full weight."""
    d2 = torch.cdist(x, x) ** 2
    if bandwidth is None:
        n = x.shape[0]
        off = d2[~torch.eye(n, dtype=torch.bool, device=x.device)]
        bw2 = torch.quantile(off, float(quantile)).clamp_min(1e-6).detach()
    else:
        bw2 = torch.tensor(float(bandwidth) ** 2, device=x.device)
    return torch.exp(-d2 / (2.0 * bw2))


def _bstd(e: torch.Tensor) -> torch.Tensor:
    """Per-dimension batch standardisation: fixes the scale (no blow-up of an unnormalised dot
    product) while keeping each sample's norm -- unlike L2 normalisation, which discards it."""
    return (e - e.mean(0)) / (e.std(0) + 1e-6)


def similarity(gz: torch.Tensor, hw: torch.Tensor, sim: str = "cosine") -> torch.Tensor:
    """cosine: <g/|g|, h/|h|> (v1; the output norm is untrained).  dot: <bstd(g), bstd(h)> / d,
    the same scale as a cosine but every output direction, including the norm, is trained.
    euclid: -|bstd(g) - bstd(h)|^2 / (2d) = dot - (|bstd(g)|^2 + |bstd(h)|^2) / (2d), unnormalised distance critic."""
    if sim == "cosine":
        return F.normalize(gz, dim=1) @ F.normalize(hw, dim=1).t()
    if sim == "dot":
        return _bstd(gz) @ _bstd(hw).t() / gz.shape[1]
    if sim == "euclid":            # negative squared distance (Zimmermann et al. 2021, Thm 5: affine identifiability)
        a, b = _bstd(gz), _bstd(hw)        # expanded form: cdist's sqrt has no gradient at distance 0
        return -(a.pow(2).sum(1, keepdim=True) + b.pow(2).sum(1)[None, :] - 2.0 * a @ b.t()) / (2.0 * gz.shape[1])
    raise ValueError(f"unknown similarity {sim!r}")


def xcond_infonce(gz: torch.Tensor, hw: torch.Tensor, kappa: torch.Tensor | None, tau: float,
                  sim: str = "cosine") -> torch.Tensor:
    s = similarity(gz, hw, sim) / float(tau)                              # (n, n)
    n = s.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=s.device)
    if kappa is None:
        logw = torch.zeros_like(s)
    else:
        logw = torch.log(kappa.clamp_min(1e-12))
    logw = logw.masked_fill(eye, 0.0)                                     # positive pair has weight 1
    # row-wise (z_i anchors) and column-wise (w_j anchors), symmetric
    loss_z = -(s.diagonal() - torch.logsumexp(s + logw, dim=1))
    loss_w = -(s.diagonal() - torch.logsumexp(s.t() + logw.t(), dim=1))
    return 0.5 * (loss_z.mean() + loss_w.mean())


def xcond_spectral_contrastive(gz: torch.Tensor, hw: torch.Tensor, kappa: torch.Tensor | None) -> torch.Tensor:
    """X-conditional spectral contrastive loss (HaoChen et al. 2021 form, kappa-weighted negatives):
        L = -2 mean_i s_ii + sum_{i!=j} w_ij s_ij^2 / sum_{i!=j} w_ij,   s = <bstd(g), bstd(h)> / d
    Positive pairs (same patient) are pulled together; negatives are pushed to ZERO similarity, with
    X-similar negatives weighted up (kappa) exactly as in the X-conditional InfoNCE.  With linear heads
    its minimiser is a low-rank factorisation of the cross-modal covariance, so the output stays linear."""
    s = similarity(gz, hw, "dot")
    n = s.shape[0]
    off = ~torch.eye(n, dtype=torch.bool, device=s.device)
    w = torch.ones_like(s) if kappa is None else kappa
    w = w.masked_fill(~off, 0.0)
    return -2.0 * s.diagonal().mean() + (w * s.pow(2)).sum() / w.sum().clamp_min(1e-12)


def xcond_barlow(gz: torch.Tensor, hw: torch.Tensor, x: torch.Tensor | None, lambda_off: float = 1.0) -> torch.Tensor:
    """X-conditional Barlow Twins: residualise both views on X (within the batch), standardise, and
    drive their cross-correlation matrix to the identity:  sum_k (1 - C_kk)^2 + lambda_off sum_{k!=l} C_kl^2.
    Each output dimension is pushed to be maximally correlated with its partner in the other modality
    and uncorrelated with the others -- a soft CCA; with linear heads the minimiser is CCA's."""
    rz = residualize_on(gz, x) if x is not None else gz
    rw = residualize_on(hw, x) if x is not None else hw
    rz, rw = _bstd(rz), _bstd(rw)
    c = rz.t() @ rw / rz.shape[0]
    diag = torch.diagonal(c)
    return (1.0 - diag).pow(2).sum() + float(lambda_off) * (c - torch.diag(diag)).pow(2).sum()


def residualize_on(e: torch.Tensor, x: torch.Tensor, ridge: float = 1e-2) -> torch.Tensor:
    """e - X_aug beta, beta = ridge least squares within the batch (differentiable)."""
    n = x.shape[0]
    xa = torch.cat([torch.ones(n, 1, device=x.device, dtype=x.dtype), x], dim=1)
    xtx = xa.t() @ xa + ridge * torch.eye(xa.shape[1], device=x.device, dtype=x.dtype)
    beta = torch.linalg.solve(xtx, xa.t() @ e)
    return e - xa @ beta


def spectral_penalty(gz: torch.Tensor, hw: torch.Tensor, x: torch.Tensor):
    """Returns (penalty, sigma_min_detached, sigma_max_detached)."""
    rz = residualize_on(gz, x)
    rw = residualize_on(hw, x)
    rz = (rz - rz.mean(0)) / (rz.std(0) + 1e-6)
    rw = (rw - rw.mean(0)) / (rw.std(0) + 1e-6)
    c = rz.t() @ rw / rz.shape[0]
    # d x d: tiny. svdvals has no MPS kernel, so compute it on CPU (autograd flows back).
    s = torch.linalg.svdvals(c.cpu() if c.device.type == 'mps' else c).to(c.device)
    logs = torch.log(s + 1e-6)
    pen = logs.var() - logs.mean()          # flat spectrum AND large singular values
    return pen, s.min().detach(), s.max().detach()
