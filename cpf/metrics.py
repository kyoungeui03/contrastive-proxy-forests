"""CATE accuracy metrics (both scales) + subgroup bias."""
from __future__ import annotations

import numpy as np


def cate_metrics(pred, truth) -> dict:
    p = np.asarray(pred, float).ravel()
    t = np.asarray(truth, float).ravel()
    ok = np.isfinite(p) & np.isfinite(t)
    p, t = p[ok], t[ok]
    if len(p) < 2:
        return {"rmse": float("nan"), "mae": float("nan"), "bias": float("nan"), "pearson": float("nan"),
                "sign_acc": float("nan"), "n_eval": int(len(p))}
    err = p - t
    pear = float(np.corrcoef(p, t)[0, 1]) if p.std() > 0 and t.std() > 0 else float("nan")
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
            "bias": float(np.mean(err)), "pearson": pear,
            "sign_acc": float(np.mean(np.sign(p) == np.sign(t))),
            "mean_pred": float(p.mean()), "mean_true": float(t.mean()),
            "std_pred": float(p.std()), "std_true": float(t.std()), "n_eval": int(len(p)),
            "ate_abs_err": float(abs(p.mean() - t.mean()))}


def subgroup_bias(pred, truth, X, n_groups: int = 4) -> dict:
    """Bias within quartiles of the TRUE tau and within quartiles of X[:,0]: the quantity
    that in-sample serving distorts and average metrics hide."""
    p = np.asarray(pred, float).ravel()
    t = np.asarray(truth, float).ravel()
    x0 = np.asarray(X, float)[:, 0]
    out = {}
    for name, key in (("tau", t), ("x0", x0)):
        q = np.quantile(key, np.linspace(0, 1, n_groups + 1))
        g = np.clip(np.searchsorted(q, key, side="right") - 1, 0, n_groups - 1)
        biases = [float(np.mean(p[g == k] - t[g == k])) if np.any(g == k) else float("nan") for k in range(n_groups)]
        out[f"subgroup_bias_{name}_quartiles"] = biases
        out[f"subgroup_maxabs_bias_{name}"] = float(np.nanmax(np.abs(biases)))
    return out
