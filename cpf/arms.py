"""Benchmark arms = estimator x usage x representation.

Usage lanes:
  proximal   NC-CSF engine; Z <- representation of the treatment-side modality, W <- of the outcome-side modality
  covariate  the representations of both modalities are appended to X (no negative-control roles)
  none       X only
Representations (8 per modality unless --d says otherwise; built in cpf.representations):
  cca        CPF: X-conditional ridge CCA of the two raw-input dictionaries (the method of the paper)
  cca_nox    the same CCA without X-conditioning (ablation)
  infonce    a contrastive InfoNCE head on the same inputs, in place of the closed form (ablation)
  pca        PCA of the same inputs: NC-CSF with generic compression, the common practice
  pls, dcca  other representation learners: partial least squares and Deep CCA
  embed      the base embeddings themselves, uncompressed
  dict       the raw-input dictionary itself, uncompressed (thousands of columns)
  oracle     the true confounder U (synthetic data only)
  tabular    hand-picked tabular proxies of a real-data bundle (conventional NC-CSF)
"""
from __future__ import annotations

import numpy as np

from .baselines import RSFSLearner, RSFTLearner
from .engine import CSFNoProximal, ProximalNCCSF, RGRFCSF, get_profile

ARMS = {
    # CPF and its ablations, all on the NC-CSF engine
    "cpf_cca":       {"est": "nccsf", "usage": "proximal",  "rep": "cca"},        # CPF
    "cpf_cca_nox":   {"est": "nccsf", "usage": "proximal",  "rep": "cca_nox"},    # without X-conditioning
    "csf_cca":       {"est": "csf",   "usage": "covariate", "rep": "cca"},        # CPF proxies as covariates, no bridges
    "cpf_infonce":   {"est": "nccsf", "usage": "proximal",  "rep": "infonce"},    # InfoNCE heads instead of the closed form
    "nccsf":         {"est": "nccsf", "usage": "proximal",  "rep": "pca"},        # NC-CSF with PCA proxies
    "nccsf_oracle":  {"est": "nccsf", "usage": "proximal",  "rep": "oracle"},     # NC-CSF with the true U
    "csf_x":         {"est": "csf",   "usage": "none",      "rep": None},         # the same forest on X only
    # other representation learners in the same NC-CSF engine
    "nccsf_pls":     {"est": "nccsf", "usage": "proximal",  "rep": "pls"},
    "nccsf_dcca":    {"est": "nccsf", "usage": "proximal",  "rep": "dcca"},
    "nccsf_embed":   {"est": "nccsf", "usage": "proximal",  "rep": "embed"},
    "nccsf_dict":    {"est": "nccsf", "usage": "proximal",  "rep": "dict"},       # the raw dictionary, uncompressed
    "nccsf_tabular": {"est": "nccsf", "usage": "proximal",  "rep": "tabular"},    # hand-picked proxies (real data)
    # external baselines
    "grf_cov":       {"est": "grf",   "usage": "covariate", "rep": "pca"},        # R grf causal survival forest, X + PCA
    "grf_x":         {"est": "grf",   "usage": "none",      "rep": None},
    "grf_full":      {"est": "grf",   "usage": "covariate", "rep": "dict"},       # X + every dictionary column
    "rsf_t_cov":     {"est": "rsf_t", "usage": "covariate", "rep": "pca"},        # random survival forest T-learner
    "rsf_s_cov":     {"est": "rsf_s", "usage": "covariate", "rep": "pca"},        # random survival forest S-learner
}
# The arm sets of the paper's runs (scripts/run_bench_shard.py --arms <preset>)
PAPER_ARMS = ("nccsf_oracle", "nccsf", "cpf_cca_nox", "cpf_cca", "csf_cca", "csf_x", "cpf_infonce",
              "grf_x", "grf_cov", "rsf_t_cov", "rsf_s_cov")                  # main benchmark and scale sweeps
STYLE_SWEEP_ARMS = ("nccsf_oracle", "nccsf", "cpf_cca", "csf_x", "grf_cov")    # style multiplier 0 -> 16
POOL_SWEEP_ARMS = ("nccsf_oracle", "nccsf", "cpf_cca", "csf_x")                # unlabeled pool size
DSWEEP_ARMS = ("nccsf", "cpf_cca")                                             # proxy dimension d
BASELINES_ARMS = ("cpf_cca", "nccsf", "nccsf_pls", "nccsf_dcca", "nccsf_embed", "grf_full")
RAWPROXY_ARMS = ("cpf_cca", "nccsf", "nccsf_oracle")      # raw vs compressed; nccsf_dict runs as its own array (slow)
REAL_ARMS = ("cpf_cca", "nccsf", "csf_x")                 # real data; nccsf_tabular runs with --tab-version
# Arms that never read a learned proxy (X only, or the true U): identical under --inputs embed and raw, so a raw-input
# run may reuse their finished rows from an embed run of the same plan (run_bench_shard.py --reuse-from).
INPUT_FREE_ARMS = ("nccsf_oracle", "csf_x", "grf_x")
ARM_PRESETS = {"paper": PAPER_ARMS, "style_sweep": STYLE_SWEEP_ARMS, "pool_sweep": POOL_SWEEP_ARMS,
               "dsweep": DSWEEP_ARMS, "baselines": BASELINES_ARMS, "rawproxy": RAWPROXY_ARMS,
               "rawproxy_dict": ("nccsf_dict",), "real": REAL_ARMS}
TARGET_AGNOSTIC = {"rsf_s", "rsf_t"}              # estimate survival curves: one fit, both scales
OOF_SERVABLE = {"nccsf"}                          # in-sample tau served out-of-fold
LEARNED = {"pca", "cca", "cca_nox", "infonce", "pls", "dcca", "embed", "dict"}


def reps_needed(arms) -> set[str]:
    return {ARMS[a]["rep"] for a in arms if ARMS[a]["rep"] in LEARNED}


def proxies(arm: str, split, reps: dict, split_name: str):
    """(Z, W) handed to the estimator.  For covariate / none lanes these are the extra covariate
    blocks the wrappers append to X ([X, W, Z]); for 'none' they are empty."""
    spec = ARMS[arm]
    n = split.n
    if spec["usage"] == "none":
        empty = np.zeros((n, 0))
        return empty, empty
    r = spec["rep"]
    if r == "oracle":                 # the single unmeasured confounder U, fed as both proxies
        u = np.asarray(split.U, float).reshape(n, 1)
        return u.copy(), u.copy()
    if r == "tabular":
        return split.Z_tab, split.W_tab
    if r == "dict":                   # thousands of columns go to R through CSV files: 4 decimals keep them small
        z, w = reps[r][split_name]
        return np.round(z, 4), np.round(w, 4)
    return reps[r][split_name]


def covariates(arm: str, split, reps: dict, split_name: str) -> np.ndarray:
    z, w = proxies(arm, split, reps, split_name)
    return np.column_stack([np.asarray(split.X, float), np.asarray(w, float).reshape(split.n, -1),
                            np.asarray(z, float).reshape(split.n, -1)])


def make_estimator(arm: str, *, target: str | None, horizon: float | None, engine_profile, random_state: int, n_jobs: int):
    est = ARMS[arm]["est"]
    if est == "nccsf":
        return ProximalNCCSF(target=target, horizon=horizon, profile=engine_profile, random_state=random_state, n_jobs=n_jobs)
    if est == "csf":
        return CSFNoProximal(target=target, horizon=horizon, profile=engine_profile, random_state=random_state, n_jobs=n_jobs)
    if est == "grf":
        return RGRFCSF(target=target, horizon=horizon, profile=engine_profile, random_state=random_state)
    p = get_profile(engine_profile)
    if est == "rsf_t":
        return RSFTLearner(n_estimators=p.n_estimators, min_samples_leaf=p.min_samples_leaf, random_state=random_state, n_jobs=n_jobs)
    if est == "rsf_s":
        return RSFSLearner(n_estimators=p.n_estimators, min_samples_leaf=p.min_samples_leaf, random_state=random_state, n_jobs=n_jobs)
    raise KeyError(est)
