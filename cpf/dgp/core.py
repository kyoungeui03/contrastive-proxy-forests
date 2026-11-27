"""Core synthetic DGP = the NC-CSF paper's generator (arXiv 2608.19749 App. D.2), refactored
PARAM-FIRST so a 3,000-row training set, a 20,000-row held-out test set and an unlabeled
pretraining pool can be drawn from ONE population.

    X ~ N(0, I_p),  U ~ N(0, 1),  V ~ N(0, 1),  P ~ N(0, 1)          (mutually independent)
    logit P(A=1) = b0 + X'alpha + gamma_u U                            (linear treatment)
                 = b0 + sum alpha'_k s(X) + gamma_u sigmoid(U)          (nonlinear treatment)
                   + gamma_p P                                          (M4 "prescriber preference" only)
    eta_0 = X'beta + beta_u U  [+ X1^2, X2^2, X1*U, 0.5 sigmoid(U) terms if nonlinear outcome]
    eta_1 = eta_0 + tau_logHR
    T_a   = lam * exp(-eta_a / k) * (-log u)^(1/k)    (Weibull PH, same u for both arms)
    C     = lam_c * exp(-eta_c / k_c) * (-log u')^(1/k_c),  eta_c = X'beta_c + 0.3 U
    time  = min(T_A, C),  event = 1{T_A <= C};  lam_c calibrated to 35% censoring.

What is NEW relative to the paper:
  * V  -- a shared factor that enters BOTH modalities but neither A nor T nor C.  It is not a
          confounder; it is the "shared non-confounding signal" trap.  (Formally the
          proximal conditions hold with the latent (U, V): V affects neither A nor Y.)
  * P  -- a prescriber-preference factor that moves A and enters ONLY the Z modality (stress
          scenario M4).  Z may affect A under proximal identification; adjusting for a Z proxy
          as a covariate instead amplifies bias (Z-bias).  gamma_p = 0 everywhere else.
  * the paper's tabular proxies Z_tab, W_tab (a = 1.5) are still produced so an optional
    reference arm can reproduce the NC-CSF paper's construction; no default arm uses them.

Every random block has its own stream keyed by [seed, split, STREAM], so the train / test /
pretrain splits of one cell never reuse another cell's draws.

Robust family (every default reproduces the original DGP bit for bit -- the new latents come
from their OWN streams and every new term is skipped while its coefficient is 0):
  U stays the SINGLE unmeasured confounder (as in NC-CSF).  The two extra latents move T only:
  R   written into Z ONLY: Z carries outcome information beyond U, i.e. Z ⊥ Y | A,U,X is VIOLATED (ZY)
  Q   written into W ONLY: W carries outcome information beyond U -- ALLOWED for an outcome proxy (ASYM)
  ZY and ASYM are the same structure on opposite sides: the pair shows the asymmetry of the proximal
  assumptions.
  tau_u_mod   the treated log hazard ratio shifts with U: effect modification by the confounder (EMOD)
  k_t_treated a treated-arm Weibull shape != k_t: non-proportional hazards (NONPH)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import gammainc

PARAM_STREAM = 7_001
ROW_STREAM = 7_002
V_STREAM = 7_003
P_STREAM = 7_004
R_STREAM = 7_006
Q_STREAM = 7_007
CAL_EXTRA_STREAM = 7_008      # calibration draws of R, Q (keeps the main calibration stream untouched)
SPLIT_IDS = {"train": 1, "test": 2, "pretrain": 3}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def weibull_time(u01, k, lam, eta):
    u01 = np.clip(u01, 1e-12, 1 - 1e-12)
    scale = lam * np.exp(-eta / k)
    return scale * (-np.log(u01)) ** (1.0 / k)


def calibrate_intercept(linpred, target_prev, max_iter=60):
    lo, hi = -20.0, 20.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if sigmoid(mid + linpred).mean() < target_prev:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class CoreConfig:
    p_x: int = 5
    a_prevalence: float = 0.5
    gamma_u_in_a: float = 1.0
    gamma_p_in_a: float = 0.0          # M4 only
    k_t: float = 1.5
    lam_t: float = 0.4
    tau_log_hr: float = -0.6
    beta_u_in_t: float = 0.8
    k_c: float = 1.2
    beta_u_in_c: float = 0.3
    target_censor_rate: float = 0.35
    linear_treatment: bool = True
    linear_outcome: bool = True
    # paper-style tabular proxies (BASE_CONFIG of the NC-CSF benchmark: a = 1.5)
    p_z: int = 1
    p_w: int = 1
    aZ: float = 1.5
    sigma_z: float = 0.8
    aW: float = 1.5
    sigma_w: float = 0.8
    n_calibration: int = 20000
    # ---- robust family; defaults = original DGP ----
    beta_r_in_t: float = 0.0            # Z-only factor R -> T (exclusion violation for Z; no effect on A)
    beta_q_in_t: float = 0.0            # W-only factor Q -> T (valid for W; no effect on A)
    tau_u_mod: float = 0.0              # treated log HR += tau_u_mod * U
    k_t_treated: float | None = None    # treated-arm Weibull shape; None = k_t (proportional hazards)

    @property
    def k_treated(self) -> float:
        return self.k_t if self.k_t_treated is None else float(self.k_t_treated)



@dataclass
class CoreParams:
    alpha: np.ndarray
    alpha_nonlinear: np.ndarray | None
    b0: float
    beta_t: np.ndarray
    beta_squared: np.ndarray | None
    beta_interact: np.ndarray | None
    beta_c: np.ndarray
    lam_c: float
    b_z: np.ndarray
    b_w: np.ndarray


@dataclass
class CoreSample:
    X: np.ndarray
    U: np.ndarray
    V: np.ndarray
    P: np.ndarray
    A: np.ndarray
    T0: np.ndarray
    T1: np.ndarray
    C: np.ndarray
    time: np.ndarray
    event: np.ndarray
    eta_t0: np.ndarray
    eta_t1: np.ndarray
    Z_tab: np.ndarray
    W_tab: np.ndarray
    extra: dict = field(default_factory=dict)
    R: np.ndarray | None = None
    Q: np.ndarray | None = None

    @property
    def n(self):
        return len(self.A)


def _x_nonlinear(X):
    p = X.shape[1]
    return np.column_stack([sigmoid(X[:, i]) for i in range(min(3, p))]
                           + [X[:, i] * X[:, (i + 1) % p] for i in range(min(2, p))])


def treat_linpred(X, U, cfg: CoreConfig, pr: CoreParams, P=None):
    if cfg.linear_treatment:
        lp = X @ pr.alpha + cfg.gamma_u_in_a * U
    else:
        lp = _x_nonlinear(X) @ pr.alpha_nonlinear + cfg.gamma_u_in_a * sigmoid(U)
    if cfg.gamma_p_in_a != 0.0:
        if P is None:
            raise ValueError("gamma_p_in_a != 0 needs P")
        lp = lp + cfg.gamma_p_in_a * P
    return lp


def event_eta(X, U, cfg: CoreConfig, pr: CoreParams, R=None, Q=None):
    p = X.shape[1]
    if cfg.linear_outcome:
        eta0 = X @ pr.beta_t + cfg.beta_u_in_t * U
    else:
        x_sq = X[:, : min(2, p)] ** 2
        x_int = X[:, 0:1] * U.reshape(-1, 1)
        nonlin = x_sq @ pr.beta_squared + x_int @ pr.beta_interact + 0.5 * sigmoid(U)
        eta0 = X @ pr.beta_t + cfg.beta_u_in_t * U + nonlin
    if cfg.beta_r_in_t != 0.0:
        eta0 = eta0 + cfg.beta_r_in_t * R
    if cfg.beta_q_in_t != 0.0:
        eta0 = eta0 + cfg.beta_q_in_t * Q
    eta1 = eta0 + cfg.tau_log_hr
    if cfg.tau_u_mod != 0.0:
        eta1 = eta1 + cfg.tau_u_mod * U
    return eta0, eta1


def draw_params(cfg: CoreConfig, seed: int) -> CoreParams:
    """All coefficients once per dataset; intercept and censoring scale calibrated on a large
    calibration draw so they are POPULATION quantities shared by every split."""
    rng = np.random.default_rng([int(seed), PARAM_STREAM])
    p = cfg.p_x
    alpha = rng.normal(scale=0.5, size=p)
    alpha_nl = None if cfg.linear_treatment else rng.normal(scale=0.3, size=min(3, p) + min(2, p))
    beta_t = rng.normal(scale=0.4, size=p)
    beta_sq = None if cfg.linear_outcome else rng.normal(scale=0.2, size=min(2, p))
    beta_int = None if cfg.linear_outcome else rng.normal(scale=0.2, size=1)
    beta_c = rng.normal(scale=0.3, size=p)
    b_z = rng.normal(scale=0.3, size=(p, cfg.p_z))
    b_w = rng.normal(scale=0.3, size=(p, cfg.p_w))
    pr = CoreParams(alpha, alpha_nl, 0.0, beta_t, beta_sq, beta_int, beta_c, 1.0, b_z, b_w)
    nc = int(cfg.n_calibration)
    Xc = rng.normal(size=(nc, p))
    Uc = rng.normal(size=nc)
    Pc = rng.normal(size=nc)
    xrng = np.random.default_rng([int(seed), CAL_EXTRA_STREAM])
    Rc, Qc = xrng.normal(size=nc), xrng.normal(size=nc)
    pr.b0 = float(calibrate_intercept(treat_linpred(Xc, Uc, cfg, pr, Pc), cfg.a_prevalence))
    Ac = rng.binomial(1, sigmoid(pr.b0 + treat_linpred(Xc, Uc, cfg, pr, Pc)))
    e0, e1 = event_eta(Xc, Uc, cfg, pr, Rc, Qc)
    ut = rng.random(nc)
    Tc = np.where(Ac == 1, weibull_time(ut, cfg.k_treated, cfg.lam_t, e1), weibull_time(ut, cfg.k_t, cfg.lam_t, e0))
    eta_c = Xc @ pr.beta_c + cfg.beta_u_in_c * Uc
    uc = rng.random(nc)
    lo, hi = 1e-8, 1e6
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        rate = (weibull_time(uc, cfg.k_c, mid, eta_c) < Tc).mean()
        if rate < cfg.target_censor_rate:
            hi = mid
        else:
            lo = mid
    pr.lam_c = float(0.5 * (lo + hi))
    return pr


def sample(cfg: CoreConfig, pr: CoreParams, n: int, seed: int, split: int | str = 0) -> CoreSample:
    split_id = SPLIT_IDS.get(split, split) if isinstance(split, str) else int(split)
    rng = np.random.default_rng([int(seed), int(split_id), ROW_STREAM])
    vrng = np.random.default_rng([int(seed), int(split_id), V_STREAM])
    prng = np.random.default_rng([int(seed), int(split_id), P_STREAM])
    n, p = int(n), cfg.p_x
    X = rng.normal(size=(n, p))
    U = rng.normal(size=n)
    V = vrng.normal(size=n)
    P = prng.normal(size=n)
    R = np.random.default_rng([int(seed), int(split_id), R_STREAM]).normal(size=n)
    Q = np.random.default_rng([int(seed), int(split_id), Q_STREAM]).normal(size=n)
    Z_tab = cfg.aZ * U[:, None] + X @ pr.b_z + rng.normal(scale=cfg.sigma_z, size=(n, cfg.p_z))
    W_tab = cfg.aW * U[:, None] + X @ pr.b_w + rng.normal(scale=cfg.sigma_w, size=(n, cfg.p_w))
    A = rng.binomial(1, sigmoid(pr.b0 + treat_linpred(X, U, cfg, pr, P)), size=n).astype(int)
    e0, e1 = event_eta(X, U, cfg, pr, R, Q)
    ut = rng.random(n)
    T0 = weibull_time(ut, cfg.k_t, cfg.lam_t, e0)
    T1 = weibull_time(ut, cfg.k_treated, cfg.lam_t, e1)
    eta_c = X @ pr.beta_c + cfg.beta_u_in_c * U
    C = weibull_time(rng.random(n), cfg.k_c, pr.lam_c, eta_c)
    T = np.where(A == 1, T1, T0)
    time = np.minimum(T, C)
    event = (T <= C).astype(int)
    return CoreSample(X=X, U=U, V=V, P=P, A=A, T0=T0, T1=T1, C=C, time=time, event=event,
                      eta_t0=e0, eta_t1=e1, Z_tab=Z_tab, W_tab=W_tab,
                      extra={"split": split if isinstance(split, str) else None}, R=R, Q=Q)


# ---------------------------------------------------------------------------
# Ground truth on both scales (closed form under Weibull PH).  tau is the INDIVIDUAL effect
# given (X, U) -- the same target the NC-CSF censored benchmark scores against
# (as in the NC-CSF paper's code).
# ---------------------------------------------------------------------------
def _scale(cfg, eta, k=None):
    k = cfg.k_t if k is None else k
    return cfg.lam_t * np.exp(-np.asarray(eta, float) / k)


def survival_prob_given_eta(cfg, eta, h, k=None):
    k = cfg.k_t if k is None else k
    return np.exp(-((float(h) / _scale(cfg, eta, k)) ** k))


def rmst_given_eta(cfg, eta, h, k=None):
    k = cfg.k_t if k is None else k
    s = _scale(cfg, eta, k)
    upper = (float(h) / np.maximum(s, 1e-12)) ** k
    return s * math.gamma(1.0 + 1.0 / k) * gammainc(1.0 / k, upper)


def true_effects(cfg: CoreConfig, eta_t0, eta_t1, *, target: str, horizon: float):
    """(m0, m1, tau) with tau = m1 - m0 on the requested scale; tau > 0 = benefit."""
    k1 = cfg.k_treated                    # treated-arm shape (= k_t unless NONPH)
    if target == "survival.probability":
        m0, m1 = survival_prob_given_eta(cfg, eta_t0, horizon), survival_prob_given_eta(cfg, eta_t1, horizon, k1)
    elif target == "RMST":
        m0, m1 = rmst_given_eta(cfg, eta_t0, horizon), rmst_given_eta(cfg, eta_t1, horizon, k1)
    else:
        raise ValueError(target)
    return m0, m1, m1 - m0
