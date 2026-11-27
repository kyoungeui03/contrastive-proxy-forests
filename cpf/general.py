"""CPF proxies in NON-SURVIVAL proximal estimation (continuous and binary outcomes).

One dataset = the survival benchmark's dataset (same seed: X, U, V, A and both modalities bit-identical) with the
outcome replaced by a continuous and a binary outcome (cpf.dgp.outcomes).  Stage 1 is exactly the paper's
(cpf.bench.load_or_build_reps: raw-input dictionary, fitted on the unlabeled pool only) and is shared by both outcome
types; Stage 2 swaps the survival estimators for non-survival ones:

  ncf_*    the NC-CSF paper's model for UNCENSORED outcomes (external/nccsf/non_censored, FinalNoncensoredModel;
           vendored from the engine snapshot b9a8ee3 with one n_jobs pass-through patch), with CPF / PCA / true-U
           proxies, the raw dictionary (ncf_dict), or none (ncf_x: same engine, X only)
  cf_*     a causal forest (EconML CausalForestDML, the NC-CSF paper's non-censored baseline) with X + PCA-8 of both
           modalities as covariates (cf_cov) or X only (cf_x)

Forest sizes follow the survival runs' engine profile (cpf.engine.PROFILES, `depth` by default) for NC-CF and the
causal forest alike.  Every arm is scored on the held-out test rows against the individual truth tau(X, U).
Rows go to <out>/rows.jsonl (key: case | setting | rep | outcome | arm; the outcome kind is stored as `target` so
cpf.bench.load_done resumes them).
"""
from __future__ import annotations

import importlib
import re
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import __version__
from .arms import LEARNED
from .bench import BenchConfig, _append_row, build_cell, load_done, load_or_build_reps, row_key, stable_config
from .dgp import BENCH_DEFAULTS, OUTCOME_KINDS, draw_outcome_params, sample_outcomes, true_tau
from .engine import get_profile
from .metrics import cate_metrics, subgroup_bias
from .paths import resolve_engine_root
from .representations import RepConfig

GENERAL_ARMS = {
    "ncf_cca":      {"est": "ncf",   "usage": "proximal",  "rep": "cca"},      # CPF proxies
    "ncf_pca":      {"est": "ncf",   "usage": "proximal",  "rep": "pca"},      # the NC-CSF practice
    "ncf_oracle":   {"est": "ncf",   "usage": "proximal",  "rep": "oracle"},   # the true U
    "ncf_x":        {"est": "ncf",   "usage": "none",      "rep": None},       # same engine, X only
    "ncf_dict":     {"est": "ncf",   "usage": "proximal",  "rep": "dict"},     # the raw dictionary, uncompressed
    "cf_cov":       {"est": "cf",    "usage": "covariate", "rep": "pca"},      # covariate adjustment (as GRF-cov)
    "cf_x":         {"est": "cf",    "usage": "none",      "rep": None},
}
GENERAL_DEFAULT_ARMS = ("ncf_cca", "ncf_pca", "ncf_oracle", "ncf_x", "cf_cov", "cf_x")
GENERAL_PRESETS = {"general": GENERAL_DEFAULT_ARMS, "rawproxy": ("ncf_cca", "ncf_pca", "ncf_oracle", "ncf_x"),
                   "rawproxy_dict": ("ncf_dict",)}
PATCH_PATTERN = r"n_jobs=self\._n_jobs,\s*#\s*CPF patch"


# ---------------------------------------------------------------------------------------------------------------------
# the vendored non-censored NC-CSF: locate, verify, import
# ---------------------------------------------------------------------------------------------------------------------
_NC_CACHE: dict = {}


def verify_noncensored(root: Path | None = None) -> dict:
    root = Path(root) if root else resolve_engine_root()
    f = root / "non_censored" / "final_noncensored_model.py"
    b = root / "non_censored" / "econml_noncensored_baseline.py"
    if not (f.is_file() and b.is_file()):
        raise RuntimeError(f"non-censored NC-CSF not found under {root}/non_censored (vendored in external/nccsf)")
    if not re.search(PATCH_PATTERN, f.read_text()):
        raise RuntimeError(f"{f} lacks the CPF n_jobs patch: the final causal forest would use every core of the node. "
                           "Use the vendored snapshot in external/nccsf (unset CPF_NCCSF_ROOT).")
    return {"root": str(root), "final": str(f), "baseline": str(b)}


def load_noncensored(root: Path | None = None):
    """(FinalNoncensoredModel, BaseNoncensoredModel) from the VERIFIED root; refuses a shadowing `non_censored`."""
    rep = verify_noncensored(root)
    key = str(Path(rep["root"]).resolve())
    if key in _NC_CACHE:
        return _NC_CACHE[key]
    if key not in sys.path:
        sys.path.insert(0, key)
    mod = sys.modules.get("non_censored")
    if mod is not None and not str(Path(mod.__file__).resolve()).startswith(key):
        for name in [m for m in list(sys.modules) if m == "non_censored" or m.startswith("non_censored.")]:
            del sys.modules[name]
    fm = importlib.import_module("non_censored.final_noncensored_model")
    bm = importlib.import_module("non_censored.econml_noncensored_baseline")
    for m in (fm, bm):
        got = str(Path(m.__file__).resolve())
        if not got.startswith(key):
            raise RuntimeError(f"non_censored import resolved to {got}, not under the verified root {key}")
    _NC_CACHE[key] = (fm.FinalNoncensoredModel, bm.BaseNoncensoredModel)
    return _NC_CACHE[key]


# ---------------------------------------------------------------------------------------------------------------------
# estimators: fit(X, A, Y, Z, W) / predict(X, W, Z)
# ---------------------------------------------------------------------------------------------------------------------
def _clip(tau, kind):
    tau = np.asarray(tau, float).ravel()
    return np.clip(tau, -1.0, 1.0) if kind == "binary" else tau


class NCCF:
    """The non-censored NC-CSF (an NC causal forest) at the survival runs' forest sizes."""

    def __init__(self, *, kind: str, profile="depth", random_state: int = 42, n_jobs: int = 1):
        p = get_profile(profile)
        if p.q_kind not in ("logit", "poly2", "rf"):
            raise ValueError(f"profile {p.name}: q_kind {p.q_kind!r} has no non-censored counterpart")
        self.kind = kind
        self.kw = dict(cv=p.cv, random_state=int(random_state), q_kind=p.q_kind, q_trees=p.q_trees,
                       h_n_estimators=p.h_n_estimators, n_estimators=p.n_estimators,
                       min_samples_leaf=p.min_samples_leaf, n_jobs=int(n_jobs))
        self.model = None

    @staticmethod
    def _block(M, n):
        """The engine needs >= 1 proxy column; the X-only reference (ncf_x) gets one constant zero column, which
        carries no information (constant for the logistic q, never split on by the trees)."""
        M = np.asarray(M, float).reshape(n, -1)
        return np.zeros((n, 1)) if M.shape[1] == 0 else M

    def fit(self, X, A, Y, Z, W):
        Final, _ = load_noncensored()
        n = len(np.asarray(A))
        self.model = Final(**self.kw).fit_components(np.asarray(X, float), np.asarray(A, float), np.asarray(Y, float),
                                                     self._block(Z, n), self._block(W, n))
        return self

    def predict(self, X, W, Z):
        n = len(np.asarray(X))
        return _clip(self.model.effect_from_components(np.asarray(X, float), self._block(W, n),
                                                       self._block(Z, n)), self.kind)


class CausalForestCov:
    """EconML CausalForestDML on [X, W, Z] (the NC-CSF paper's non-censored EconML baseline), forest sized like NC-CF."""

    def __init__(self, *, kind: str, profile="depth", random_state: int = 42, n_jobs: int = 1):
        p = get_profile(profile)
        self.kind = kind
        self.kw = dict(cv=p.cv, random_state=int(random_state), n_estimators=p.n_estimators,
                       min_samples_leaf=p.min_samples_leaf, n_jobs=int(n_jobs))
        self.model = None

    def fit(self, X, A, Y, Z, W):
        _, Base = load_noncensored()
        self.model = Base(**self.kw).fit_components(np.asarray(X, float), np.asarray(A, float), np.asarray(Y, float),
                                                    np.asarray(Z, float), np.asarray(W, float))
        return self

    def predict(self, X, W, Z):
        return _clip(self.model.effect_from_components(np.asarray(X, float), np.asarray(W, float),
                                                       np.asarray(Z, float)), self.kind)


def make_general_estimator(arm: str, *, kind: str, profile, random_state: int, n_jobs: int):
    est = GENERAL_ARMS[arm]["est"]
    if est == "ncf":
        return NCCF(kind=kind, profile=profile, random_state=random_state, n_jobs=n_jobs)
    if est == "cf":
        return CausalForestCov(kind=kind, profile=profile, random_state=random_state, n_jobs=n_jobs)
    raise KeyError(est)


def general_proxies(arm: str, split, reps: dict, split_name: str):
    """(Z, W) for the estimator: learned proxies, the true U (oracle; both roles), or empty blocks (X only)."""
    spec = GENERAL_ARMS[arm]
    n = split.n
    if spec["usage"] == "none":
        return np.zeros((n, 0)), np.zeros((n, 0))
    if spec["rep"] == "oracle":
        u = np.asarray(split.U, float).reshape(n, 1)
        return u.copy(), u.copy()
    return reps[spec["rep"]][split_name]


def general_reps_needed(arms) -> set:
    return {GENERAL_ARMS[a]["rep"] for a in arms if GENERAL_ARMS[a]["rep"] in LEARNED}


# ---------------------------------------------------------------------------------------------------------------------
# config + one dataset
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class GeneralConfig:
    n_test: int = BENCH_DEFAULTS["n_test"]
    n_pretrain: int = BENCH_DEFAULTS["n_pretrain"]
    n_train_override: int | None = None          # smoke only; settings define n_train
    engine_profile: str = "depth"
    arms: tuple = GENERAL_DEFAULT_ARMS
    outcomes: tuple = OUTCOME_KINDS
    reps: RepConfig = field(default_factory=lambda: RepConfig(inputs="raw"))
    n_jobs: int = 1
    seed_base: int = 20261021                     # = BenchConfig: the survival datasets' seeds
    stage1_fit: str = "pretrain"                  # the paper's: Stage 1 on the unlabeled pool only
    sigma_y: float = 1.0
    binary_base_rate: float = 0.5

    def bench(self) -> BenchConfig:
        """The survival bench config that builds the SAME dataset and Stage 1 (no survival target, no survival arm)."""
        return BenchConfig(n_test=self.n_test, n_pretrain=self.n_pretrain, n_train_override=self.n_train_override,
                           targets=(), engine_profile=self.engine_profile, arms=(), reps=self.reps, n_jobs=self.n_jobs,
                           seed_base=self.seed_base, stage1_fit=self.stage1_fit)


def general_config_to_dict(gcfg: GeneralConfig) -> dict:
    d = asdict(gcfg)
    d["reps"] = stable_config(d["reps"])
    d["engine"] = asdict(get_profile(gcfg.engine_profile))
    d["round"] = "general"
    return d


def _score(row, tau, truth, X):
    m = cate_metrics(tau, truth)
    if np.std(truth) < 1e-9:          # a constant effect (continuous outcome outside EMOD): tau - tau is rounding noise
        m["pearson"] = float("nan")
    row.update({f"test_{k}": v for k, v in m.items()})
    row.update({f"test_{k}": v for k, v in subgroup_bias(tau, truth, X).items()})
    return m["n_eval"] == len(truth)


def run_general_cell(case_spec: dict, setting: dict, rep: int, gcfg: GeneralConfig, out_dir: Path,
                     done: set | None = None, log=print) -> list[dict]:
    out_dir = Path(out_dir)
    done = done if done is not None else load_done(out_dir)
    cid, sid = case_spec["case_id"], setting["setting_id"]
    for a in gcfg.arms:
        if a not in GENERAL_ARMS:
            raise KeyError(f"unknown arm {a}; known: {sorted(GENERAL_ARMS)}")
    for k in gcfg.outcomes:
        if k not in OUTCOME_KINDS:
            raise KeyError(f"unknown outcome {k}; known: {OUTCOME_KINDS}")
    todo = {a: [k for k in gcfg.outcomes if row_key(cid, sid, rep, k, a) not in done] for a in gcfg.arms}
    todo = {a: ks for a, ks in todo.items() if ks}
    if not todo:
        log(f"  dataset case={cid} {sid} rep={rep}: all done")
        return []
    load_noncensored()                             # fail before Stage 1 if the vendored model is missing / unpatched
    t_cell = time.time()
    bcfg = gcfg.bench()
    cell = build_cell(case_spec, setting, rep, bcfg)
    op = draw_outcome_params(cell.cfg, cell.params, cell.seed, sigma_y=gcfg.sigma_y,
                             binary_base_rate=gcfg.binary_base_rate)
    y = {nm: sample_outcomes(getattr(cell, nm), op, cell.seed, nm) for nm in ("train", "test")}
    truth = {k: true_tau(k, cell.test, op) for k in OUTCOME_KINDS}
    t_rep = time.time()
    # the cache key uses the representations of the FULL requested arm list (as the survival bench)
    need = general_reps_needed(gcfg.arms)
    from_cache = load_or_build_reps(cell, bcfg, (), out_dir, log=log, need=need)
    rep_seconds = time.time() - t_rep
    base = {"cpf_version": __version__, "round": "general", "engine_profile": gcfg.engine_profile,
            "case_id": int(cid), "case_slug": case_spec["slug"], "setting_id": sid, "family": setting["family"],
            "rep": int(rep), "seed": int(cell.seed), "n_train": int(cell.train.n), "n_test": int(cell.test.n),
            "n_pretrain": int(cell.pretrain.n), "p_x": int(cell.cfg.p_x), "snr_z": cell.mod_params.cfg.snr_z,
            "snr_w": cell.mod_params.cfg.snr_w, "v_load": setting["v_load"], "style_ratio": setting.get("style_ratio", 0.0),
            "d_rep": int(gcfg.reps.d), "inputs": gcfg.reps.inputs, "stage1_fit": gcfg.stage1_fit,
            "rep_build_seconds": rep_seconds, "reps_from_cache": bool(from_cache),
            "treated_frac_train": float(cell.train.A.mean()), "b_y": op.b_y, "sigma_y": op.sigma_y}
    dic = cell.rep_info.get("dictionary") if cell.rep_info else None
    if dic:
        base.update({"dict_band": dic["band"], "dict_ridge": dic["ridge"], "dict_dim_z": dic["dims"][0],
                     "dict_dim_w": dic["dims"][1]})
    rows = []
    rs = int(cell.seed % 2**31)
    for arm, kinds in todo.items():
        spec = GENERAL_ARMS[arm]
        common = dict(base, arm=arm, est=spec["est"], usage=spec["usage"], rep_kind=spec["rep"] or "none")
        if spec["rep"] in cell.diag:
            common.update(cell.diag[spec["rep"]])
        Ztr, Wtr = general_proxies(arm, cell.train, cell.reps, "train")
        Zte, Wte = general_proxies(arm, cell.test, cell.reps, "test")
        for kind in kinds:
            yt = y["train"][kind]
            row = dict(common, target=kind, outcome=kind, y_mean_train=float(np.mean(yt)),
                       y_sd_train=float(np.std(yt)), true_ate_test=float(np.mean(truth[kind])),
                       true_tau_sd_test=float(np.std(truth[kind])),
                       naive_diff_train=float(yt[cell.train.A == 1].mean() - yt[cell.train.A == 0].mean()))
            try:
                t0 = time.time()
                est = make_general_estimator(arm, kind=kind, profile=gcfg.engine_profile, random_state=rs,
                                             n_jobs=gcfg.n_jobs)
                est.fit(cell.train.X, cell.train.A, yt, Ztr, Wtr)
                row["fit_seconds"] = time.time() - t0
                t1 = time.time()
                tau_test = est.predict(cell.test.X, Wte, Zte)
                row["predict_seconds"] = time.time() - t1
                ok = _score(row, tau_test, truth[kind], cell.test.X)
                row["status"] = "ok" if ok else "partial"
                log(f"  [{cid:>2}/{sid}/r{rep}] {kind:>10s} {arm:<13s} test_rmse={row['test_rmse']:.4f} "
                    f"bias={row['test_bias']:+.4f} fit={row['fit_seconds']:.0f}s")
            except Exception as e:  # noqa: BLE001 -- one failing arm must not kill the dataset
                row["status"] = "error"
                row["error"] = f"{type(e).__name__}: {e}"
                row["traceback"] = traceback.format_exc()[-2000:]
                log(f"  [{cid:>2}/{sid}/r{rep}] {kind:>10s} {arm:<13s} ERROR {row['error']}")
            row["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            _append_row(out_dir, row)
            rows.append(row)
    log(f"  dataset done in {time.time() - t_cell:.0f}s (representations {rep_seconds:.0f}s)")
    return rows
