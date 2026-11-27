"""Point fit and bootstrap of one arm on a real-data bundle, and the summary the paper reports.

NC-CSF-engine arms are served out-of-fold on the analysis rows and bootstrapped with Dirichlet weights (every
replicate refits the whole Stage 2); other arms use i.i.d. resampling.  Replicate b depends on [seed, b] alone and
is shared across arms, so contrasts between arms are paired.  Replicates are stored as rep_XXX.npy and reloaded on
resume.  Stage 1 is fitted once on the pool (scripts/realdata/run_real.py); the bootstrap is over Stage 2.
"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import numpy as np

from cpf import stats as S
from cpf.arms import ARMS, OOF_SERVABLE, TARGET_AGNOSTIC, make_estimator


# ---------------------------------------------------------------------------
# summaries
# ---------------------------------------------------------------------------
def summarize(tau_point, reps, *, target, horizon, time_, event, A, label):
    ate = float(tau_point.mean())
    ates = reps.mean(1) if len(reps) else np.array([])
    out = {"arm": label, "target": target, "horizon": horizon, "ate": ate, "n": int(len(tau_point)),
           "att": float(tau_point[A == 1].mean()), "sd_tau": float(tau_point.std()), "B": int(len(reps))}
    if len(reps) >= 20:
        out["ci_percentile"] = S.percentile_ci(ates)
        out["ci_bca"] = S.bca_ci(ates, ate, sample=tau_point)
        out["p_percentile"] = S.percentile_p(ates)
    if target == "survival.probability":
        risk0 = S.km_risk(time_[A == 0], event[A == 0], horizon)
        rr = S.rr_from_survprob(ate, risk0)
        out["risk0_km"] = risk0
        out["rr"] = rr
        if np.isfinite(rr) and rr <= 0:          # ATE larger than the control risk: RR undefined
            out["rr_undefined"] = f"ATE {ate:+.4f} exceeds control risk {risk0:.4f} (implied risk1 < 0)"
            rr = float("nan")
        if "ci_percentile" in out:
            lo, hi = out["ci_percentile"]
            null_side = lo if ate > 0 else hi    # tau-scale bound on the null side
            ev = S.e_value(rr, S.rr_from_survprob(null_side, risk0))
            if lo <= 0.0 <= hi:
                ev["e_value_ci"] = 1.0
            out.update(ev)
        else:
            out.update(S.e_value(rr))
    return out


# ---------------------------------------------------------------------------
# one arm: point fit + bootstrap
# ---------------------------------------------------------------------------
class Data:
    def __init__(self, X, A, T, E, reps, ztab, wtab):
        self.X, self.A, self.T, self.E, self.reps, self.ztab, self.wtab = X, A, T, E, reps, ztab, wtab
        self.n = len(A)

    def proxies(self, arm):
        spec = ARMS[arm]
        if spec["usage"] == "none":
            e = np.zeros((self.n, 0))
            return e, e
        if spec["rep"] == "tabular":
            return self.ztab, self.wtab
        return self.reps[spec["rep"]]["all"]

    def features(self, arm):
        z, w = self.proxies(arm)
        return np.column_stack([self.X, w, z])


def one_fit(arm, target, h, d: Data, args, *, weights=None, idx=None, seed=0):
    """tau for ALL analysis rows from a fit on rows `idx` (i.i.d.) or with `weights` (Dirichlet)."""
    spec = ARMS[arm]
    rows = np.arange(d.n) if idx is None else idx
    est = make_estimator(arm, target=target, horizon=h, engine_profile=args.engine_profile, random_state=seed, n_jobs=args.n_jobs)
    if spec["est"] in TARGET_AGNOSTIC:
        F = d.features(arm)
        est.fit(F[rows], d.A[rows], d.T[rows], d.E[rows])
        return est.tau(F, target=target, horizon=h)
    Z, W = d.proxies(arm)
    kw = {} if weights is None else {"sample_weight": weights}
    est.fit(d.X[rows], d.A[rows], d.T[rows], d.E[rows], Z[rows], W[rows], **kw)
    if spec["est"] in OOF_SERVABLE and idx is None:
        return est.predict(d.X, W, Z, mode="oof", training_rows=True)
    return est.predict(d.X, W, Z, mode="production")


def write_text_atomic(path: Path, text: str) -> None:
    """Write through a uniquely named temporary file and os.replace: the bootstrap array tasks of one folder start
    together and write the same run_spec.json / .prediction_mode, and a reader must never see the file truncated."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    os.replace(tmp, path)


def fit_point_and_boot(arm, target, h, d: Data, args, *, n_boot, out_dir: Path, log):
    spec = ARMS[arm]
    proximal = spec["est"] in OOF_SERVABLE
    mode, scheme = ("oof", "dirichlet") if proximal else ("production", "iid")
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / ".prediction_mode"
    if marker.exists() and marker.read_text().strip() != f"{mode}|{scheme}":
        raise RuntimeError(f"{out_dir} was started with {marker.read_text().strip()!r}; refusing to mix with {mode}|{scheme}")
    write_text_atomic(marker, f"{mode}|{scheme}")
    pt = out_dir / "tau_point.npy"
    if pt.exists():
        tau_point = np.load(pt)
    else:
        tau_point = one_fit(arm, target, h, d, args, seed=args.seed)
        np.save(pt, tau_point)
    # --boot-range lo:hi (run_real.py): fit only replicates lo..hi-1 and reload any other finished one.  Replicate b
    # depends on [seed, b] alone, so chunked tasks write exactly the files one task would.
    lo, hi = getattr(args, "boot_range", None) or (0, n_boot)
    reps = []
    for b in range(n_boot):
        f = out_dir / f"rep_{b:03d}.npy"
        if f.exists():
            reps.append(np.load(f)); continue
        if not lo <= b < hi:
            continue
        t0 = time.time()
        rng = np.random.default_rng([int(args.seed), int(b)])      # per replicate, shared across arms (paired)
        if scheme == "dirichlet":
            tau_b = one_fit(arm, target, h, d, args, weights=S.dirichlet_weights(d.n, rng), seed=args.seed)
        else:
            tau_b = one_fit(arm, target, h, d, args, idx=rng.integers(0, d.n, d.n), seed=args.seed)
        tmp = f.with_name(f.name + ".tmp")          # a task killed mid-write leaves no truncated rep_XXX.npy
        with tmp.open("wb") as fh:
            np.save(fh, tau_b)
        os.replace(tmp, f)
        reps.append(tau_b)
        log(f"    {arm}/{target} rep {b + 1}/{n_boot} ({time.time() - t0:.0f}s) ATE={tau_b.mean():+.4f}")
    return tau_point, np.asarray(reps), mode, scheme
