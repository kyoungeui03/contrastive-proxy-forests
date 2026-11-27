"""The NC-CSF engine: locate, verify, wrap.

WHY A VERIFIER: the engine is a separate repository (vendored in external/nccsf at commit b9a8ee3).  An engine
without its corrections does not crash; it returns plausible but wrong survival-probability numbers, so CPF
refuses to run on one.  The patterns below are the load-bearing lines of each correction, plus the two
attributes the out-of-fold serving depends on.

WHAT THE WRAPPER ADDS:
  (2) censoring_clip_min = 0.05 by default, and a final CATE clip on BOTH scales
      (the engine clips survprob to [-1,1]; RMST is clipped to [-h,h] here, as
      censored_baseline does).
  (3) horizon-inside-follow-up guard is the caller's job (cpf.stats.assert_horizon_inside_followup).
  (6) prediction modes production / oof / oof_oob (cpf.serving) and sample_weight
      pass-through for the Dirichlet bootstrap.
"""
from __future__ import annotations

import importlib
import re
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .paths import resolve_engine_root

# (relative path, regex on the load-bearing line, description)
REQUIRED_FIXES: list[tuple[str, str, str]] = [
    ("censored/final_censored_model.py", r"censoring_clip_min",
     "(2) IPCW weight cap configurable in the MODEL"),
    ("censored/final_censored_model.py", r"censoring_feature_index",
     "conditional censoring design restrictable to a column subset"),
    ("censored/censored_baseline.py", r"event_delta\s*\[[^\]]*horizon[^\]]*\]\s*=\s*0",
     "(1) horizon-reachers labelled CENSORED (not events) in the CSF baseline"),
    ("censored/censored_baseline.py", r"target_inputs\[\s*[\"']event_delta[\"']\s*\]",
     "(1) arm event model consumes event_delta (CSF baseline)"),
    ("censored/final_censored_model.py", r"event_delta\s*\[[^\]]*horizon[^\]]*\]\s*=\s*0",
     "(1) horizon-reachers labelled CENSORED (not events) in the final model"),
    ("censored/final_censored_model.py", r"target_inputs\[\s*[\"']event_delta[\"']\s*\]",
     "(1) arm event model consumes event_delta (final model)"),
    ("censored/censored_baseline.py", r"censoring_clip_min\s*(?::[^=\n]*)?=\s*(?:0\.05|5e-2)",
     "(2) censoring-weight floor 0.05 in the CSF baseline"),
    ("censored/censored_baseline.py", r"clip\(\s*tau\s*,\s*-1(?:\.0)?\s*,\s*1(?:\.0)?\s*,?\s*\)",
     "(2) survprob CATE clipped to [-1,1] (CSF baseline)"),
    ("censored/final_censored_model.py", r"clip\(\s*tau\s*,\s*-1(?:\.0)?\s*,\s*1(?:\.0)?\s*,?\s*\)",
     "(2) survprob CATE clipped to [-1,1] (final model)"),
    ("censored/final_censored_model.py", r"self\._train_x_final\s*=\s*self\._dml_model\.training_x_final\(\)",
     "(6) stage-1 out-of-fold final matrix cached (oof serving)"),
    ("censored/final_censored_model.py", r"def fit_components\([^)]*sample_weight",
     "(6) fit_components accepts sample_weight (Dirichlet bootstrap)"),
    ("censored/final_censored_model.py", r"survived\s*=\s*\(y_time\s*>\s*float\(horizon\)\)\s*\|\s*\(\(y_time\s*>=\s*float\(horizon\)\)",
     "(3-A) horizon-reachers (time >= h) count as survivors in the survprob target"),
]


def _git_short(root: Path) -> str | None:
    stamp = root / ".engine_commit"          # the commit of a snapshot (a vendored copy has no .git)
    if stamp.is_file():
        return stamp.read_text().strip() or None
    try:
        top = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                             capture_output=True, text=True, timeout=10, check=False)
        if top.returncode != 0 or Path(top.stdout.strip()).resolve() != root.resolve():
            return None
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10, check=False)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def check_engine(root: Path | None = None) -> dict:
    root = Path(root) if root else resolve_engine_root()
    rep = {"root": str(root), "commit": _git_short(root), "checks": [], "missing": [], "ok": False}
    for rel, pat, desc in REQUIRED_FIXES:
        try:
            ok = bool(re.search(pat, (root / rel).read_text(encoding="utf-8", errors="replace")))
            detail = None if ok else "pattern not found"
        except FileNotFoundError:
            ok, detail = False, "file missing"
        rep["checks"].append({"file": rel, "description": desc, "ok": ok, "detail": detail})
        if not ok:
            rep["missing"].append(f"{rel}: {desc} [{detail}]")
    rep["ok"] = not rep["missing"]
    return rep


def verify_engine(root: Path | None = None) -> dict:
    rep = check_engine(root)
    if not rep["ok"]:
        lines = ["NC-CSF ENGINE IS STALE OR INCOMPLETE -- refusing to run.",
                 f"  engine: {rep['root']} (commit {rep['commit'] or 'unknown'})", "Missing:"]
        lines += [f"  - {m}" for m in rep["missing"]]
        lines += ["", "Use the snapshot in external/nccsf, or set CPF_NCCSF_ROOT to a checkout of "
                  "github.com/kyoungeui03/nccsf at b9a8ee3."]
        raise RuntimeError("\n".join(lines))
    return rep


_ENGINE_CACHE: dict[str, SimpleNamespace] = {}


def load_engine(root: Path | None = None, *, verify: bool = True) -> SimpleNamespace:
    root = Path(root) if root else resolve_engine_root()
    key = str(root.resolve())
    if key in _ENGINE_CACHE:
        return _ENGINE_CACHE[key]
    if verify:
        rep = verify_engine(root)
    else:
        rep = check_engine(root)
    if key not in sys.path:
        sys.path.insert(0, key)
    # Guard against a DIFFERENT `censored` package already imported.
    mod = sys.modules.get("censored")
    if mod is not None and not str(Path(mod.__file__).resolve()).startswith(key):
        for name in [m for m in list(sys.modules) if m == "censored" or m.startswith("censored.")]:
            del sys.modules[name]
    fcm = importlib.import_module("censored.final_censored_model")
    cb = importlib.import_module("censored.censored_baseline")
    for m in (fcm, cb):   # the VERIFIED files must be the IMPORTED files (PYTHONPATH could shadow them)
        got = str(Path(m.__file__).resolve())
        if not got.startswith(key):
            raise RuntimeError(f"engine import resolved to {got}, not under the verified root {key}; "
                               f"a different 'censored' package shadows it on sys.path")
    try:
        grf_mod = importlib.import_module("censored.grf_censored_baseline")
        GRF = grf_mod.GRFCensoredBaseline
    except Exception:  # noqa: BLE001 -- R backend is optional
        GRF = None
    ns = SimpleNamespace(root=root, report=rep, commit=rep["commit"],
                         FinalCensoredModel=fcm.FinalCensoredModel,
                         CensoredBaseline=cb.CensoredBaselineCensoredSurvivalForest,
                         GRFCensoredBaseline=GRF)
    _ENGINE_CACHE[key] = ns
    return ns


# ---------------------------------------------------------------------------
# Engine profiles
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EngineProfile:
    """Forest / nuisance sizes.  `depth` = the settings the s4-3 runtime numbers were
    measured under (cv=3, 500 trees, 300 h-trees); `paper` = run_5model_benchmark
    defaults; `smoke` = tiny."""
    name: str
    cv: int
    n_estimators: int
    min_samples_leaf: int
    h_n_estimators: int
    q_trees: int = 300
    censoring_clip_min: float = 0.05        # fix (2); engine default is 0.01
    censoring_mode: str = "conditional"     # paper main spec
    censoring_estimator: str = "cox"
    q_kind: str = "logit"                  # treatment bridge q(Z, X): engine default = plain (linear) logistic


PROFILES = {
    "depth": EngineProfile("depth", cv=3, n_estimators=500, min_samples_leaf=20, h_n_estimators=300),
    "paper": EngineProfile("paper", cv=5, n_estimators=200, min_samples_leaf=20, h_n_estimators=600),
    "smoke": EngineProfile("smoke", cv=2, n_estimators=40, min_samples_leaf=10, h_n_estimators=40, q_trees=40),
    # DIAGNOSTIC only: flexible treatment bridge, to test whether learned proxies lose to PCA because the
    # linear q bridge cannot use a nonlinearly encoded U.  Not a reporting profile.
    "depth_qhgb": EngineProfile("depth_qhgb", cv=3, n_estimators=500, min_samples_leaf=20, h_n_estimators=300,
                                q_kind="hgb"),
}


def get_profile(name_or_profile, **overrides) -> EngineProfile:
    p = name_or_profile if isinstance(name_or_profile, EngineProfile) else PROFILES[str(name_or_profile)]
    return replace(p, **overrides) if overrides else p


def clip_bound(target: str, horizon: float | None) -> float:
    """survprob CATE is a difference of probabilities -> [-1,1]; RMST CATE -> [-h,h]."""
    if str(target) == "survival.probability":
        return 1.0
    return float(horizon) if horizon else float("inf")


def _clip(tau, target, horizon):
    b = clip_bound(target, horizon)
    return np.clip(np.asarray(tau, dtype=float).ravel(), -b, b) if np.isfinite(b) else np.asarray(tau, float).ravel()


# ---------------------------------------------------------------------------
# Wrappers (uniform contract: fit(X, A, time, event, Z, W[, sample_weight]) / predict(X, W, Z))
# ---------------------------------------------------------------------------
class ProximalNCCSF:
    """NC-CSF (proximal) on arbitrary proxy blocks: hand-picked tabular proxies, learned
    CPF embeddings, or the true U (oracle)."""

    def __init__(self, *, target: str, horizon: float, profile="depth", random_state: int = 42,
                 n_jobs: int = 1, engine=None, **overrides):
        self.engine = engine or load_engine()
        self.profile = get_profile(profile, **overrides)
        self.target, self.horizon = str(target), float(horizon)
        self.random_state, self.n_jobs = int(random_state), int(n_jobs)
        self.model = None
        self.n_train_ = None

    def fit(self, X, A, time, event, Z, W, sample_weight=None):
        p = self.profile
        self.model = self.engine.FinalCensoredModel(
            target=self.target, horizon=self.horizon, cv=p.cv, random_state=self.random_state,
            n_estimators=p.n_estimators, min_samples_leaf=p.min_samples_leaf,
            h_n_estimators=p.h_n_estimators, q_trees=p.q_trees,
            censoring_mode=p.censoring_mode, censoring_estimator=p.censoring_estimator,
            censoring_clip_min=p.censoring_clip_min, q_kind=p.q_kind, n_jobs=self.n_jobs,
        )
        kw = {} if sample_weight is None else {"sample_weight": np.asarray(sample_weight, float)}
        self.model.fit_components(X=np.asarray(X, float), A=np.asarray(A, float),
                                  time=np.asarray(time, float), event=np.asarray(event, float),
                                  Z=np.asarray(Z, float), W=np.asarray(W, float), **kw)
        self.n_train_ = int(len(np.asarray(A)))
        return self

    @property
    def train_x_final(self):
        return None if self.model is None else getattr(self.model, "_train_x_final", None)

    def predict(self, X, W, Z, *, mode: str = "production", training_rows: bool = False):
        from .serving import predict_tau
        if self.model is None:
            raise RuntimeError("fit first")
        tau = predict_tau(self.model, X=X, W=W, Z=Z, mode=mode, training_rows=training_rows)
        return _clip(tau, self.target, self.horizon)


class CSFNoProximal:
    """The engine's own no-proximal causal survival forest (CensoredBaseline): W, Z enter as
    ordinary covariates, no bridge.  = arm 4 'grf CSF' in Python (R grf is RGRFCSF)."""

    def __init__(self, *, target, horizon, profile="depth", random_state=42, n_jobs=1, engine=None, **overrides):
        self.engine = engine or load_engine()
        self.profile = get_profile(profile, **overrides)
        self.target, self.horizon = str(target), float(horizon)
        self.random_state, self.n_jobs = int(random_state), int(n_jobs)
        self.model = None

    def fit(self, X, A, time, event, Z, W, sample_weight=None):
        if sample_weight is not None:
            raise NotImplementedError("CensoredBaseline has no sample_weight; use iid bootstrap for it.")
        p = self.profile
        self.model = self.engine.CensoredBaseline(
            target=self.target, horizon=self.horizon, cv=p.cv, random_state=self.random_state,
            n_estimators=p.n_estimators, min_samples_leaf=p.min_samples_leaf,
            censoring_estimator=p.censoring_estimator, censoring_clip_min=p.censoring_clip_min,
            n_jobs=self.n_jobs,
        )
        self.model.fit_components(np.asarray(X, float), np.asarray(A, float), np.asarray(time, float),
                                  np.asarray(event, float), np.asarray(Z, float), np.asarray(W, float))
        return self

    def predict(self, X, W, Z, *, mode: str = "production", training_rows: bool = False):
        del mode, training_rows  # no bridge -> nothing to serve out-of-fold
        return _clip(self.model.effect_from_components(np.asarray(X, float), np.asarray(W, float),
                                                       np.asarray(Z, float)), self.target, self.horizon)


class RGRFCSF:
    """R grf::causal_survival_forest through the engine's wrapper (optional: needs Rscript + grf)."""

    def __init__(self, *, target, horizon, profile="depth", random_state=42, engine=None, **overrides):
        self.engine = engine or load_engine()
        p = get_profile(profile, **overrides)
        n_estimators, min_samples_leaf = p.n_estimators, p.min_samples_leaf
        if self.engine.GRFCensoredBaseline is None:
            raise RuntimeError("R grf baseline unavailable (censored.grf_censored_baseline failed to import)")
        self.target, self.horizon = str(target), float(horizon)
        self.model = self.engine.GRFCensoredBaseline(target=self.target, horizon=self.horizon,
                                                     n_estimators=int(n_estimators),
                                                     min_samples_leaf=int(min_samples_leaf),
                                                     random_state=int(random_state))

    def fit(self, X, A, time, event, Z, W, sample_weight=None):
        if sample_weight is not None:
            raise NotImplementedError("R grf wrapper has no sample_weight.")
        self.model.fit_components(np.asarray(X, float), np.asarray(A, float), np.asarray(time, float),
                                  np.asarray(event, float), np.asarray(Z, float), np.asarray(W, float))
        return self

    def predict(self, X, W, Z, *, mode="production", training_rows=False):
        del mode, training_rows
        return _clip(self.model.effect_from_components(np.asarray(X, float), np.asarray(W, float),
                                                       np.asarray(Z, float)), self.target, self.horizon)


def r_grf_available() -> bool:
    import shutil
    rs = shutil.which("Rscript")
    if not rs:
        return False
    try:
        out = subprocess.run([rs, "-e", 'quit(status = as.integer(!requireNamespace("grf", quietly = TRUE)))'],
                             capture_output=True, text=True, timeout=60, check=False)
        return out.returncode == 0
    except Exception:  # noqa: BLE001
        return False


