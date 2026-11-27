"""Post-hoc diagnostics for learned proxies.

  conditional_cross_cov_spectrum : singular values of Cov(Z~, W~ | X) (residualized on X,
                                   standardized).  sigma_min is the relevance quantity of
                                   the relevance condition / the denominator of the bias bound.
  relevance_r2                   : oracle-only (synthetic).  Incremental R^2 of a latent
                                   (U, or the non-confounding V) regressed on [Z~, W~]
                                   beyond X.  R^2(U) = proxy strength; R^2(V) = leakage.
  bias_bound                     : C * eps / sigma_min with eps = 1 - R^2(U) (a reporting
                                   convention; C is not estimated).
"""
from __future__ import annotations

import numpy as np


def _residualize(E, X, ridge=1e-3):
    n = len(X)
    xa = np.column_stack([np.ones(n), np.asarray(X, float)])
    beta = np.linalg.solve(xa.T @ xa + ridge * np.eye(xa.shape[1]), xa.T @ np.asarray(E, float))
    return np.asarray(E, float) - xa @ beta


def conditional_cross_cov_spectrum(Zt, Wt, X) -> dict:
    rz = _residualize(Zt, X)
    rw = _residualize(Wt, X)
    rz = (rz - rz.mean(0)) / (rz.std(0) + 1e-9)
    rw = (rw - rw.mean(0)) / (rw.std(0) + 1e-9)
    c = rz.T @ rw / len(rz)
    s = np.linalg.svd(c, compute_uv=False)
    return {"singular_values": s.tolist(), "sigma_min": float(s.min()), "sigma_max": float(s.max()),
            "effective_rank": float(np.exp(-(np.sum((s / s.sum()) * np.log(s / s.sum() + 1e-12))))) if s.sum() > 0 else 0.0}


def _r2_ridge(y, F, ridge=1e-2):
    n = len(y)
    fa = np.column_stack([np.ones(n), np.asarray(F, float)])
    beta = np.linalg.solve(fa.T @ fa + ridge * np.eye(fa.shape[1]), fa.T @ np.asarray(y, float))
    res = y - fa @ beta
    return 1.0 - float(np.var(res) / max(np.var(y), 1e-12))


def relevance_r2(target, Zt, Wt, X) -> dict:
    """Incremental R^2 of `target` explained by [Z~, W~] beyond X (linear/ridge, nonlinear
    features of the embeddings added as squares)."""
    y = np.asarray(target, float).ravel()
    X = np.asarray(X, float)
    E = np.column_stack([Zt, Wt])
    E2 = np.column_stack([E, E ** 2])
    r2_x = _r2_ridge(y, X)
    r2_full = _r2_ridge(y, np.column_stack([X, E2]))
    return {"r2_x_only": r2_x, "r2_x_plus_proxies": r2_full, "r2_incremental": max(r2_full - r2_x, 0.0)}


def bias_bound(eps: float, sigma_min: float, C: float = 1.0) -> float:
    return float(C * eps / max(sigma_min, 1e-9))


def relevance_r2_linear(target, Zt, Wt, X) -> float:
    """Incremental R^2 of `target` from [Z~, W~] beyond X with a LINEAR probe -- the model class of
    NC-CSF's treatment bridge (logistic) and Cox nuisances.  A representation can carry U fully
    (flexible probe) yet expose little of it linearly; this is the number that predicts the engine."""
    y = np.asarray(target, float).ravel()
    X = np.asarray(X, float)
    return max(_r2_ridge(y, np.column_stack([X, Zt, Wt])) - _r2_ridge(y, X), 0.0)
