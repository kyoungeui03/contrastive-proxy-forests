"""The synthetic benchmark: 12 base cases x settings, and the dataset lists (plans) of the paper's runs.

Cases, from the NC-CSF paper (arXiv 2608.19749, Table 17b; a_z = a_w = 1.5):
  C01-C04 linear treatment / linear outcome, C05-C08 linear / nonlinear outcome, C09-C12 nonlinear / nonlinear;
  within each block: informative proxies + strong confounding, informative + weak, noisy proxies + strong,
  noisy + weak.  Effects are beneficial only (tau_logHR < 0), as in that paper.  The case's proxy-quality axis
  (sigma_z, sigma_w) becomes the per-element modality SNR (1.5 / sigma)^2.  The paper uses the six strong-confounding
  cases (MAIN_STRONG_CASES) and checks the weak cases 2 and 10 on D and S8.

Settings change one thing at a time around the default D (n_train 3,000, p_x 5).  The paper reports
  group A (strong style)  S8    modality-SPECIFIC style factors (3 per modality, not shared, independent of A, T, C)
                                with per-element variance 8x the U part
                          HT3S  t3 noise + style x8
                          HBIS  one-bit coarsening + style x2
                          HALL  t3 noise + SNR x 0.25 + style x8 + shared non-confounder V x2
  group B (no style)      D     the default design
                          HV    shared non-confounding V x3: the strongest shared signal is not the confounder
                          HLOW  modality SNR x 0.05: U barely recoverable, an ill-conditioned bridge
                          RARE  event-time scale x10 (about 10-25% events before the horizon)
                          EMOD  the confounder modifies the effect
                          MULTI Z = notes + medications, W = waveform + labs
                          MISS  W missing for 40% of rows (MCAR)
  sweeps                  N1000, N8000 (n_train), X2 .. X40 (p_x), ST0 .. ST16 (style multiplier on D),
                          P500 .. P10000 (unlabeled pool size on the S8 design)
The remaining settings of the grid were defined for other checks.  ALL_SETTINGS fixes every dataset's seed
(cpf.bench.cell_seed uses the setting's index), so settings are only ever appended.

Each dataset draws a training sample (n_train), 20,000 held-out test rows and an unlabeled pool (10,000 rows by
default) from the same population.  The truth is the individual effect tau(X, U) in closed form.
"""
from __future__ import annotations

from dataclasses import replace

from .core import CoreConfig

CASE_SPECS = [
    {"case_id": 1, "slug": "lin_lin_informative_strong_large",
     "cfg": dict(beta_u_in_t=0.8, gamma_u_in_a=0.8, sigma_z=1.125, sigma_w=1.53, tau_log_hr=-0.6, linear_treatment=True, linear_outcome=True)},
    {"case_id": 2, "slug": "lin_lin_informative_weak_small",
     "cfg": dict(beta_u_in_t=0.3, gamma_u_in_a=0.2, sigma_z=1.125, sigma_w=1.53, tau_log_hr=-0.25, linear_treatment=True, linear_outcome=True)},
    {"case_id": 3, "slug": "lin_lin_noisy_strong_moderate",
     "cfg": dict(beta_u_in_t=0.9, gamma_u_in_a=0.9, sigma_z=7.35, sigma_w=4.77, tau_log_hr=-0.5, linear_treatment=True, linear_outcome=True)},
    {"case_id": 4, "slug": "lin_lin_noisy_weak_nearnull",
     "cfg": dict(beta_u_in_t=0.2, gamma_u_in_a=0.3, sigma_z=7.35, sigma_w=4.77, tau_log_hr=-0.12, linear_treatment=True, linear_outcome=True)},
    {"case_id": 5, "slug": "lin_nonlin_informative_strong_large",
     "cfg": dict(beta_u_in_t=0.8, gamma_u_in_a=0.9, sigma_z=1.125, sigma_w=1.53, tau_log_hr=-0.7, linear_treatment=True, linear_outcome=False)},
    {"case_id": 6, "slug": "lin_nonlin_informative_weak_small",
     "cfg": dict(beta_u_in_t=0.2, gamma_u_in_a=0.2, sigma_z=1.125, sigma_w=1.53, tau_log_hr=-0.3, linear_treatment=True, linear_outcome=False)},
    {"case_id": 7, "slug": "lin_nonlin_noisy_strong_moderate",
     "cfg": dict(beta_u_in_t=1.1, gamma_u_in_a=0.9, sigma_z=7.35, sigma_w=4.77, tau_log_hr=-0.5, linear_treatment=True, linear_outcome=False)},
    {"case_id": 8, "slug": "lin_nonlin_noisy_weak_nearnull",
     "cfg": dict(beta_u_in_t=0.15, gamma_u_in_a=0.25, sigma_z=7.35, sigma_w=4.77, tau_log_hr=-0.12, linear_treatment=True, linear_outcome=False)},
    {"case_id": 9, "slug": "nonlin_nonlin_informative_strong_large",
     "cfg": dict(beta_u_in_t=1.0, gamma_u_in_a=1.0, sigma_z=1.125, sigma_w=1.53, tau_log_hr=-0.7, linear_treatment=False, linear_outcome=False)},
    {"case_id": 10, "slug": "nonlin_nonlin_informative_weak_small",
     "cfg": dict(beta_u_in_t=0.2, gamma_u_in_a=0.2, sigma_z=1.125, sigma_w=1.53, tau_log_hr=-0.3, linear_treatment=False, linear_outcome=False)},
    {"case_id": 11, "slug": "nonlin_nonlin_noisy_strong_moderate",
     "cfg": dict(beta_u_in_t=1.1, gamma_u_in_a=0.9, sigma_z=7.35, sigma_w=4.77, tau_log_hr=-0.5, linear_treatment=False, linear_outcome=False)},
    {"case_id": 12, "slug": "nonlin_nonlin_noisy_weak_nearnull",
     "cfg": dict(beta_u_in_t=0.2, gamma_u_in_a=0.3, sigma_z=7.35, sigma_w=4.77, tau_log_hr=-0.12, linear_treatment=False, linear_outcome=False)},
]

_DEFAULT = dict(n_train=3000, p_x=5, snr_scale=1.0, v_load=1.0, u_map="default", noise="gaussian",
                coarsen="none", p_load=0.0, gamma_p=0.0, style_dim=0, style_ratio=0.0,
                # robust family (all off by default)
                r_rel=0.0, q_rel=0.0, t_scale=1.0, tau_u_mod=0.0, k_treated_ratio=None,
                r_in_z=0.0, q_in_w=0.0, aw_load=0.0, swap=False, multi=False, w_missing=0.0)


def _s(sid, family, **kw):
    d = dict(_DEFAULT, setting_id=sid, family=family)
    d.update(kw)
    return d


SETTINGS = [
    _s("D", "main"),
    _s("N1000", "main", n_train=1000),
    _s("N8000", "main", n_train=8000),
    _s("X2", "main", p_x=2),
    _s("X10", "main", p_x=10),
    _s("X20", "main", p_x=20),
    _s("X40", "main", p_x=40),
    _s("SNR025", "main", snr_scale=0.25),
    _s("SNR4", "main", snr_scale=4.0),
    _s("V0", "main", v_load=0.0),
    _s("M0", "stress", u_map="linear"),
    _s("M1", "stress", noise="t3"),
    _s("M2", "stress", u_map="noninjective"),
    _s("M3", "stress", coarsen="binary"),
    _s("M4", "stress", p_load=1.0, gamma_p=1.0),
]
STYLE_SETTINGS = [
    _s("S2", "style", style_dim=3, style_ratio=2.0),
    _s("S8", "style", style_dim=3, style_ratio=8.0),
]
HARD_SETTINGS = [
    _s("HLOW", "hard", snr_scale=0.05),
    _s("HT3S", "hard", noise="t3", style_dim=3, style_ratio=8.0),
    _s("HNIS", "hard", u_map="noninjective", style_dim=3, style_ratio=2.0),
    _s("HBIS", "hard", coarsen="binary", style_dim=3, style_ratio=2.0),
    _s("HALL", "hard", noise="t3", snr_scale=0.25, style_dim=3, style_ratio=8.0, v_load=2.0),
    _s("HV", "hard", v_load=3.0),
]
# Robust family.  U stays the single unmeasured confounder (as in NC-CSF).
# Strengths are RELATIVE to the case's own U effect on T (r_rel, q_rel) so every case keeps its character.
ROBUST_SETTINGS = [
    # -- proximal assumptions: violated / valid-but-asymmetric / contaminated
    _s("ZY", "robust", r_rel=0.6, r_in_z=1.0),       # Z carries outcome info beyond U: Z ⊥ Y | A,U,X VIOLATED
    _s("ASYM", "robust", q_rel=1.0, q_in_w=1.0),     # W carries outcome info beyond U: ALLOWED for W (mirror of ZY)
    _s("AW", "robust", aw_load=0.3),                 # W measured after treatment started: W ⊥ A | U,X VIOLATED
    # -- survival realism (all compatible with the common fixed horizon)
    _s("RARE", "robust", t_scale=10.0),              # event-time scale x10: ~10-25% events before h (vs 50-65%)
    _s("NONPH", "robust", k_treated_ratio=0.6),      # treated hazard has another shape: hazards cross
    _s("EMOD", "robust", tau_u_mod=0.4),             # the confounder modifies the effect
    # -- generality of the setup
    _s("SWAP", "robust", swap=True),                 # waveform plays Z, tokens play W
    _s("MULTI", "robust", multi=True),               # Z = notes + meds, W = waveform + labs
    _s("MISS", "robust", w_missing=0.4),             # W missing for 40% of rows (MCAR)
]
# Style sweep (the phase-transition figure): the style multiplier of S8 swept 0 -> 16 on the D design (ST0 = D with fresh
# seeds; ST8 = S8 with fresh seeds), so one run with one arm set traces PCA's collapse and CPF's flat line (Proposition 1).
STYLE_SWEEP_SETTINGS = [_s(f"ST{lab}", "style_sweep", style_dim=3, style_ratio=r)
                        for lab, r in (("0", 0.0), ("025", 0.25), ("05", 0.5), ("1", 1.0), ("2", 2.0), ("4", 4.0),
                                       ("8", 8.0), ("16", 16.0))]
# Pool-size sweep: the unlabeled Stage-1 pool (10,000 everywhere else) shrunk to 500 -- 5,000 on the S8 design, where
# CPF's gain lives; P10000 is the same design at the default pool size with fresh seeds (Theorem 3(c) / Theorem 5).
POOL_SETTINGS = [_s(f"P{m}", "pool", style_dim=3, style_ratio=8.0, n_pretrain=m) for m in (500, 1000, 2500, 5000, 10000)]
# appended AFTER the 15 main/stress settings: their indices (and so every existing cell seed) are unchanged
ALL_SETTINGS = SETTINGS + STYLE_SETTINGS + HARD_SETTINGS + ROBUST_SETTINGS + STYLE_SWEEP_SETTINGS + POOL_SETTINGS
SETTING_INDEX = {s["setting_id"]: i for i, s in enumerate(ALL_SETTINGS)}

BENCH_DEFAULTS = {
    "n_test": 20000,
    "n_pretrain": 10000,      # unlabeled rows for Stage 1 only (Z, W, X); never A/Y
    "rmst_horizon": 3.0,      # paper main benchmark
    "survprob_quantile": 0.9, # paper: survival probability at the q90 of observed (train) times
    "targets": ("RMST", "survival.probability"),
}

BASE_REPS = 10
# plan 'main' (the main benchmark; run with --skip-settings ZY:AW:HNIS, see MAIN_EXCLUDED)
MAIN_STRONG_CASES = (1, 3, 5, 7, 9, 11)     # every DGP block x {informative, noisy} proxies, strong confounding
MAIN_SETTINGS = ("D", "HLOW", "HT3S", "HNIS", "HBIS", "S8", "HALL", "HV",   # A. modality difficulty
                 "ZY", "ASYM", "AW",                                       # B. proximal assumptions
                 "RARE", "NONPH", "EMOD",                                  # C. survival realism
                 "SWAP", "MULTI", "MISS")                                  # D. generality of the setup
MAIN_WEAK_CASES = (2, 10)                   # weak confounding: expected ties (no harm)
MAIN_WEAK_SETTINGS = ("D", "S8")
# Skipped by the main run: settings that VIOLATE a proximal assumption (ZY: Z -> Y; AW: W measured after
# treatment) or where U is not identifiable from the proxies (HNIS: sign of U lost).
MAIN_EXCLUDED = ("ZY", "AW", "HNIS")
# Scale sweeps, the NC-CSF paper's n and d_x axes, on the 6 strong cases around setting D
# (n_train 3,000, p_x 5): sample size n_train 1,000 / 8,000 and covariate dimension p_x 2 / 10 / 20 / 40
SCALE_N_SETTINGS = ("N1000", "N8000")
SCALE_X_SETTINGS = ("X2", "X10", "X20", "X40")
# The 11 settings the paper reports (groups A and B) + the weak-confounding check: the datasets of the run with the
# other representation learners and full-feature covariate adjustment
PAPER11_SETTINGS = ("S8", "HT3S", "HBIS", "HALL", "D", "HV", "HLOW", "RARE", "EMOD", "MULTI", "MISS")
# d sweep: proxy dimension 2 / 4 / 8 / 16 / 32 (one run per d, --d), on S8 (style) and D (no style)
DSWEEP_SETTINGS = ("S8", "D")
# Non-survival outcomes on the survival datasets.  The paper's groups A and
# B minus RARE (RARE changes only the event-time scale, which no non-survival outcome uses, so it would repeat D)
GENERAL_GROUP_A = ("S8", "HT3S", "HBIS", "HALL")
GENERAL_SETTINGS = GENERAL_GROUP_A + ("D", "HV", "HLOW", "EMOD", "MULTI", "MISS")


def case_by_id(case_id: int) -> dict:
    for c in CASE_SPECS:
        if int(c["case_id"]) == int(case_id):
            return c
    raise KeyError(case_id)


def setting_by_id(setting_id: str) -> dict:
    sid = str(setting_id).upper()
    for s in ALL_SETTINGS:
        if s["setting_id"].upper() == sid:
            return s
    raise KeyError(setting_id)


def make_core_config(case_spec: dict, setting: dict) -> CoreConfig:
    cfg = CoreConfig(**case_spec["cfg"])
    cfg = replace(cfg, p_x=int(setting["p_x"]), gamma_p_in_a=float(setting["gamma_p"]))
    over = {}
    if setting.get("r_rel"):
        over["beta_r_in_t"] = setting["r_rel"] * cfg.beta_u_in_t
    if setting.get("q_rel"):
        over["beta_q_in_t"] = setting["q_rel"] * cfg.beta_u_in_t
    if setting.get("t_scale", 1.0) != 1.0:
        over["lam_t"] = float(setting["t_scale"]) * cfg.lam_t
    if setting.get("tau_u_mod"):
        over["tau_u_mod"] = float(setting["tau_u_mod"])
    if setting.get("k_treated_ratio") is not None:
        over["k_t_treated"] = float(setting["k_treated_ratio"]) * cfg.k_t
    return replace(cfg, **over) if over else cfg


def modality_snr_from_config(cfg: CoreConfig, scale: float = 1.0) -> tuple[float, float]:
    """Per-element modality SNR matched to the case's tabular proxy SNR (a/sigma)^2 with the
    paper's a = 1.5: informative cases 1.78 / 0.96, noisy-proxy cases 0.042 / 0.099."""
    return (float(scale) * (cfg.aZ / cfg.sigma_z) ** 2, float(scale) * (cfg.aW / cfg.sigma_w) ** 2)


def experiment_plan(name: str = "full") -> list[tuple[int, str, int]]:
    """Deterministic, ordered list of (case_id, setting_id, rep) datasets."""
    if name == "main":    # the ablation study: 6 strong-confounding cases x 9 settings + a weak-confounding check
        cells = [(c, s, r) for c in MAIN_STRONG_CASES for s in MAIN_SETTINGS for r in range(BASE_REPS)]
        cells += [(c, s, r) for c in MAIN_WEAK_CASES for s in MAIN_WEAK_SETTINGS for r in range(BASE_REPS)]
        return cells      # 6 x 17 x 10 + 2 x 2 x 10 = 1,060 datasets
    if name == "scale_n":  # 6 strong cases x n_train {1,000, 8,000} x 10 reps = 120 datasets
        return [(c, s, r) for c in MAIN_STRONG_CASES for s in SCALE_N_SETTINGS for r in range(BASE_REPS)]
    if name == "scale_x":  # 6 strong cases x p_x {2, 10, 20, 40} x 10 reps = 240 datasets
        return [(c, s, r) for c in MAIN_STRONG_CASES for s in SCALE_X_SETTINGS for r in range(BASE_REPS)]
    if name == "style_sweep":  # 6 strong cases x 8 style multipliers x 10 reps = 480 datasets
        return [(c, s["setting_id"], r) for c in MAIN_STRONG_CASES for s in STYLE_SWEEP_SETTINGS for r in range(BASE_REPS)]
    if name == "pool_sweep":   # 6 strong cases x 5 pool sizes x 10 reps = 300 datasets
        return [(c, s["setting_id"], r) for c in MAIN_STRONG_CASES for s in POOL_SETTINGS for r in range(BASE_REPS)]
    if name == "dsweep":       # 6 strong cases x {S8, D} x 10 reps = 120 datasets per proxy dimension
        return [(c, s, r) for c in MAIN_STRONG_CASES for s in DSWEEP_SETTINGS for r in range(BASE_REPS)]
    if name == "paper11":      # the paper's 11 settings: 6 x 11 x 10 + the weak cases on D and S8 = 700 datasets
        cells = [(c, s, r) for c in MAIN_STRONG_CASES for s in PAPER11_SETTINGS for r in range(BASE_REPS)]
        cells += [(c, s, r) for c in MAIN_WEAK_CASES for s in MAIN_WEAK_SETTINGS for r in range(BASE_REPS)]
        return cells
    if name == "general":      # 6 strong cases x 10 settings x 10 reps + the weak cases on D and S8 = 640 datasets
        cells = [(c, s, r) for c in MAIN_STRONG_CASES for s in GENERAL_SETTINGS for r in range(BASE_REPS)]
        cells += [(c, s, r) for c in MAIN_WEAK_CASES for s in MAIN_WEAK_SETTINGS for r in range(BASE_REPS)]
        return cells
    raise KeyError(name)
