"""Statistics shared by the benchmark and the real-data runner.

With these corrections:
  (3-A) `reached_h` uses time >= h           (ipcw_binary)
  (3-B) assert_horizon_inside_followup       (survprob only; RMST integrates [0,h])
  (4)   wmean_se divides by n_eff=(sum w)^2/sum w^2, not raw n
  (5)   e_value CI branch (rr-1)(bound-1) <= 0 -> E=1; rr_from_risks NaN when both <= floor
  plus km_risk, rr_from_survprob, bca_ci, percentile CI / dual p, Dirichlet weights.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm


# ---------------------------------------------------------------------------
# IPCW binary outcome (fix 3-A)
# ---------------------------------------------------------------------------
def ipcw_binary(time, event, h, X=None, censoring: str = "km"):
    """Y_i = 1{T_i <= h, event}; w = 1/G(T^-) for events before h, 1/G(h^-) for those who
    REACH h (time >= h, fix 3-A), 0 for those censored before h."""
    from lifelines import KaplanMeierFitter
    time = np.asarray(time, float)
    event = np.asarray(event, int)
    n = len(time)
    Gfn = None
    if censoring == "cox" and X is not None:
        try:
            from lifelines import CoxPHFitter
            Xa = np.asarray(X, dtype=float)
            dfc = pd.DataFrame(Xa, columns=[f"x{i}" for i in range(Xa.shape[1])])
            dfc["_t"] = time
            dfc["_c"] = (1 - event).astype(int)
            cph = CoxPHFitter(penalizer=0.1).fit(dfc, duration_col="_t", event_col="_c")
            s0 = cph.baseline_survival_.iloc[:, 0]
            t0 = s0.index.values.astype(float)
            s0v = s0.values.astype(float)
            hr = np.asarray(cph.predict_partial_hazard(dfc), dtype=float).ravel()

            def Gfn(ts, idx):
                base = np.interp(np.clip(np.asarray(ts, float) - 1e-9, 0.0, None), t0, s0v, left=1.0, right=s0v[-1])
                return np.clip(base ** hr[idx], 1e-3, 1.0)
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"IPCW: conditional Cox censoring failed ({type(e).__name__}); using marginal KM.", RuntimeWarning)
            Gfn = None
    if Gfn is None:
        kmf = KaplanMeierFitter().fit(time, event_observed=(1 - event))
        raw_Gh = float(np.asarray(kmf.predict(max(float(h) - 1e-9, 0.0)), float))
        if raw_Gh < 5e-2:
            warnings.warn(f"IPCW: G(h^-)={raw_Gh:.3g} at h={h:g} is small; weights are large.", RuntimeWarning)

        def Gfn(ts, idx=None):
            g = np.asarray(kmf.predict(np.clip(np.asarray(ts, float) - 1e-9, 0.0, None)), float)
            return np.clip(g, 1e-3, 1.0)
    Y = np.zeros(n)
    w = np.zeros(n)
    ev_before_h = (time <= h) & (event == 1)
    reached_h = (time >= h) & ~ev_before_h          # fix 3-A: >= not >
    Y[ev_before_h] = 1.0
    idx_ev = np.where(ev_before_h)[0]
    w[ev_before_h] = 1.0 / Gfn(time[ev_before_h], idx_ev)
    idx_rh = np.where(reached_h)[0]
    w[reached_h] = 1.0 / Gfn(np.full(len(idx_rh), float(h)), idx_rh)
    return Y, w


def wmean_se(score, w):
    """Weighted mean + sandwich SE: Var = sum(w^2 (s-m)^2) / (sum w)^2  (fix 4: n_eff, not n)."""
    score, w = np.asarray(score, float), np.asarray(w, float)
    m = w > 0
    s, ww = score[m], w[m]
    if ww.sum() <= 0:
        return float("nan"), float("nan")
    mean = float(np.average(s, weights=ww))
    var = float(np.sum((ww ** 2) * (s - mean) ** 2) / (ww.sum() ** 2))
    return mean, math.sqrt(max(var, 0.0))


# ---------------------------------------------------------------------------
# AIPW / TMLE on the risk scale (ignorability baselines; used in the real-data gap report)
# ---------------------------------------------------------------------------
@dataclass
class _Nuisances:
    e: np.ndarray
    mu0: np.ndarray
    mu1: np.ndarray


def _fit_nuisances(X, A, Y, w, prop_clip=0.02):
    from sklearn.linear_model import LogisticRegression
    X, A, Y, w = np.asarray(X, float), np.asarray(A, int), np.asarray(Y, float), np.asarray(w, float)
    m = w > 0
    pe = LogisticRegression(max_iter=1000, C=1.0).fit(X[m], A[m], sample_weight=w[m])
    e = np.clip(pe.predict_proba(X)[:, 1], prop_clip, 1 - prop_clip)

    def _mu(a):
        ma = m & (A == a)
        if ma.sum() < 5 or len(np.unique(Y[ma])) < 2:
            fill = float(np.average(Y[ma], weights=w[ma])) if ma.sum() else 0.0
            return np.full(len(X), fill)
        om = LogisticRegression(max_iter=1000, C=1.0).fit(X[ma], Y[ma], sample_weight=w[ma])
        return om.predict_proba(X)[:, 1]
    return _Nuisances(e=e, mu0=_mu(0), mu1=_mu(1))


def aipw_risk_ate(X, A, time, event, h, censoring="cox"):
    A = np.asarray(A, int)
    Y, w = ipcw_binary(time, event, h, X=X, censoring=censoring)
    nu = _fit_nuisances(X, A, Y, w)
    e, mu0, mu1 = nu.e, nu.mu0, nu.mu1
    score = (mu1 - mu0) + A / e * (Y - mu1) - (1 - A) / (1 - e) * (Y - mu0)
    ate, se = wmean_se(score, w)
    return {"risk_ate": ate, "se": se, "ci": (ate - 1.96 * se, ate + 1.96 * se),
            "p_treated": wmean_se(mu1, w)[0], "p_control": wmean_se(mu0, w)[0]}


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def tmle_risk_ate(X, A, time, event, h, censoring="cox"):
    import statsmodels.api as sm
    A = np.asarray(A, int)
    Y, w = ipcw_binary(time, event, h, X=X, censoring=censoring)
    nu = _fit_nuisances(X, A, Y, w)
    e, mu0, mu1 = nu.e, nu.mu0, nu.mu1
    m = w > 0
    muA = A * mu1 + (1 - A) * mu0
    H = A / e - (1 - A) / (1 - e)
    glm = sm.GLM(Y[m], H[m][:, None], family=sm.families.Binomial(), offset=_logit(muA)[m], freq_weights=w[m])
    eps = float(glm.fit().params[0])
    q1 = 1 / (1 + np.exp(-(_logit(mu1) + eps * (1 / e))))
    q0 = 1 / (1 + np.exp(-(_logit(mu0) + eps * (-1 / (1 - e)))))
    ate, _ = wmean_se(q1 - q0, w)
    ic = H * (Y - (A * q1 + (1 - A) * q0)) + (q1 - q0) - ate
    _, se = wmean_se(ic, w)
    return {"risk_ate": float(ate), "se": float(se), "ci": (ate - 1.96 * se, ate + 1.96 * se),
            "p_treated": wmean_se(q1, w)[0], "p_control": wmean_se(q0, w)[0]}


# ---------------------------------------------------------------------------
# Horizon guard (fix 3-B)
# ---------------------------------------------------------------------------
def horizon_frac_beyond(time, h) -> float:
    return float((np.asarray(time, float) > float(h)).mean())


def assert_horizon_inside_followup(time, h, min_beyond_frac=0.02) -> float:
    """grf's survival.probability CATE collapses to a silent ~0 when h sits at/past the
    administrative-censoring boundary.  Require >= min_beyond_frac of follow-up beyond h."""
    time = np.asarray(time, float)
    frac = horizon_frac_beyond(time, h)
    if frac < min_beyond_frac:
        raise ValueError(
            f"horizon h={h:g} is at/beyond the administrative-censoring boundary: only {frac:.1%} of "
            f"subjects have follow-up past h (max observed time={time.max():g}). survival.probability is "
            f"degenerate here. Use h <= {np.quantile(time, 1 - min_beyond_frac):.4g}.")
    return frac


# ---------------------------------------------------------------------------
# E-values (fix 5), KM risk, RR
# ---------------------------------------------------------------------------
def e_value(rr: float, rr_ci_bound: float | None = None) -> dict:
    def _ev(r):
        if r is None or not np.isfinite(r) or r <= 0:
            return float("nan")
        r = r if r >= 1 else 1.0 / r
        return r + math.sqrt(r * (r - 1.0))
    out = {"e_value_point": _ev(rr)}
    if rr_ci_bound is not None:
        if not (np.isfinite(rr_ci_bound) and rr_ci_bound > 0 and np.isfinite(rr)):
            out["e_value_ci"] = float("nan")
        else:
            crosses_null = (rr - 1.0) * (rr_ci_bound - 1.0) <= 0     # fix (5)
            out["e_value_ci"] = 1.0 if crosses_null else _ev(rr_ci_bound)
    return out


def rr_from_risks(p_treated: float, p_control: float, floor=1e-4) -> float:
    if p_treated <= floor and p_control <= floor:
        return float("nan")                                           # fix (5), side
    return max(p_treated, floor) / max(p_control, floor)


def rr_from_survprob(tau_surv: float, risk0: float) -> float:
    """tau_surv = S1(h)-S0(h); risk1 = risk0 - tau_surv => RR = 1 - tau_surv/risk0."""
    risk0 = float(risk0)
    if not np.isfinite(risk0) or risk0 <= 0:
        return float("nan")
    return float(1.0 - float(tau_surv) / risk0)


def km_risk(time, event, horizon) -> float:
    """Kaplan-Meier cumulative risk at horizon with tie handling."""
    time, event = np.asarray(time, float), np.asarray(event, float)
    if len(time) == 0:
        return float("nan")
    order = np.argsort(time, kind="mergesort")
    t, e = time[order], event[order]
    n, surv, i = len(t), 1.0, 0
    while i < n:
        ti = t[i]
        if ti > horizon:
            break
        j, d = i, 0
        while j < n and t[j] == ti:
            d += int(e[j] == 1)
            j += 1
        at_risk = n - i
        if d > 0 and at_risk > 0:
            surv *= 1.0 - d / at_risk
        i = j
    return float(min(max(1.0 - surv, 0.0), 1.0 - 1e-9))


def naive_surv_diff(time, event, A, horizon) -> float:
    """S1(h)-S0(h) from arm-wise KM (unadjusted)."""
    A = np.asarray(A, int)
    r1 = km_risk(np.asarray(time)[A == 1], np.asarray(event)[A == 1], horizon)
    r0 = km_risk(np.asarray(time)[A == 0], np.asarray(event)[A == 0], horizon)
    return float((1 - r1) - (1 - r0))


def km_greenwood_var(time, event, horizon) -> float:
    """Greenwood variance of the Kaplan-Meier survival at horizon (same tie handling as km_risk)."""
    t, e = np.asarray(time, float), np.asarray(event, float)
    s, acc = 1.0, 0.0
    for u in np.unique(t[(e == 1) & (t <= horizon)]):
        n, d = float((t >= u).sum()), float(((t == u) & (e == 1)).sum())
        s *= 1.0 - d / n
        acc += d / (n * (n - d)) if n > d else 0.0
    return float(s * s * acc)


def naive_surv_diff_ci(time, event, A, horizon, z: float = 1.959964) -> dict:
    """The unadjusted contrast with a Wald interval from the arm-wise Greenwood variances (independent arms)."""
    A, t, e = np.asarray(A, int), np.asarray(time, float), np.asarray(event, float)
    ate = naive_surv_diff(t, e, A, horizon)
    se = float(np.sqrt(km_greenwood_var(t[A == 1], e[A == 1], horizon) + km_greenwood_var(t[A == 0], e[A == 0], horizon)))
    return {"ate": ate, "se": se, "ci": [ate - z * se, ate + z * se]}


# ---------------------------------------------------------------------------
# Bootstrap: Dirichlet weights, percentile / BCa intervals, dual p
# ---------------------------------------------------------------------------
def dirichlet_weights(n: int, rng: np.random.Generator) -> np.ndarray:
    """Bayesian bootstrap weights (Rubin 1981): every row present once, weight random, sum n.
    The ONLY resampling scheme under which out-of-fold serving is row-aligned (fix 6)."""
    return n * rng.dirichlet(np.ones(int(n)))


def percentile_ci(reps, alpha=0.05):
    reps = np.asarray(reps, float)
    reps = reps[np.isfinite(reps)]
    return float(np.percentile(reps, 100 * alpha / 2)), float(np.percentile(reps, 100 * (1 - alpha / 2)))


def percentile_p(reps) -> float:
    """Two-sided p dual to the percentile interval, floored at 2/(B+1)."""
    reps = np.asarray(reps, float)
    reps = reps[np.isfinite(reps)]
    B = len(reps)
    if B == 0:
        return float("nan")
    n_le = int(np.sum(reps <= 0.0))
    n_gt = B - n_le
    # both tails +1-smoothed; floor is 2/(B+1) in EITHER direction
    return float(min(1.0, 2 * min((n_le + 1) / (B + 1), (n_gt + 1) / (B + 1))))


def bca_acceleration(sample) -> float:
    """Jackknife acceleration of the mean (Efron): a = sum D^3 / (6 (sum D^2)^1.5) with
    D_i = theta_bar - theta_(i) = (t_i - t_bar)/(n-1), i.e. proportional to t_i - t_bar.
    (t_bar - t_i would flip the sign of a and shift BCa the wrong way.)"""
    t = np.asarray(sample, float).ravel()
    t = t[np.isfinite(t)]
    if t.size < 3:
        return 0.0
    D = t - t.mean()
    s2 = float(np.sum(D ** 2))
    return float(np.sum(D ** 3) / (6.0 * s2 ** 1.5)) if s2 > 0 else 0.0


def bca_ci(reps, point, alpha=0.05, sample=None):
    """BCa interval; `sample` = per-patient statistic for the jackknife acceleration."""
    reps = np.asarray(reps, float)
    reps = reps[np.isfinite(reps)]
    n = len(reps)
    lo_q, hi_q = alpha / 2, 1 - alpha / 2
    pct = (float(np.percentile(reps, 100 * lo_q)), float(np.percentile(reps, 100 * hi_q)))
    if n < 20:
        return pct
    prop = float(np.mean(reps < point))
    if prop <= 1.0 / n or prop >= 1.0 - 1.0 / n:
        return pct
    z0 = norm.ppf(prop)
    a = bca_acceleration(sample) if sample is not None else 0.0
    if not (np.isfinite(z0) and np.isfinite(a)):
        return pct

    def _adj(q):
        z = norm.ppf(q)
        return norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
    p_lo, p_hi = _adj(lo_q), _adj(hi_q)
    if not (0.0 < p_lo < p_hi < 1.0) or (p_hi - p_lo) < 0.3 * (hi_q - lo_q):
        return pct
    if p_lo < 1.5 / n or p_hi > 1.0 - 1.5 / n:
        return pct
    return float(np.percentile(reps, 100 * p_lo)), float(np.percentile(reps, 100 * p_hi))


# ---------------------------------------------------------------------------
# Survival-curve summaries used by the forest-free baselines
# ---------------------------------------------------------------------------
def rmst_from_step_survival(times, surv, horizon) -> np.ndarray:
    """RMST(h) = int_0^h S(t) dt for right-continuous step curves.
    times: (m,) increasing; surv: (n, m) values S(t_k) holding on [t_k, t_{k+1}); S=1 on [0, t_0)."""
    times = np.asarray(times, float)
    surv = np.atleast_2d(np.asarray(surv, float))
    h = float(horizon)
    knots = np.concatenate([[0.0], times, [np.inf]])
    vals = np.concatenate([np.ones((surv.shape[0], 1)), surv], axis=1)      # value on [knots[k], knots[k+1])
    out = np.zeros(surv.shape[0])
    for k in range(len(knots) - 1):
        lo, hi = knots[k], min(knots[k + 1], h)
        if lo >= h:
            break
        if hi <= lo:
            continue          # zero-width knot (e.g. a time exactly 0): skip, do not stop
        out += vals[:, k] * (hi - lo)
    return out


def survprob_from_step_survival(times, surv, horizon) -> np.ndarray:
    times = np.asarray(times, float)
    surv = np.atleast_2d(np.asarray(surv, float))
    idx = np.searchsorted(times, float(horizon), side="right") - 1
    if idx < 0:
        return np.ones(surv.shape[0])
    return surv[:, idx]
