"""One benchmark dataset = (case, setting, rep):

  1. draw parameters once; draw train (n from the setting), test (20,000) and an unlabeled
     pretrain pool (10,000) from the SAME population; generate both modalities;
  2. build representations on pretrain + train rows only (base autoencoders -> PCA-8 and the
     CPF proxies); never A or Y;
  3. fit every requested arm; target-agnostic learners (RSF) are fit once and summarized
     on both scales;
  4. score against the closed-form individual truth tau(X, U) on both scales.

Serving: held-out test rows are NEW patients -> engine `production` serving (K-fold-averaged
nuisances, the engine's documented train->test path; PRIMARY metric).  Training rows are served
`oof` for NC-CSF-engine arms (stage-1 out-of-fold bridge) and in-sample for the
others; metric columns are named train_oof_* / train_insample_* accordingly.

Rows are appended to rows.jsonl; finished (case, setting, rep, target, arm) keys are skipped on
resume.  A row whose predictions are not all finite is stored with status 'partial'.
"""
from __future__ import annotations

import hashlib
import json
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import __version__
from .arms import ARMS, OOF_SERVABLE, PAPER_ARMS, TARGET_AGNOSTIC, covariates, make_estimator, proxies, reps_needed
from .dgp import (BENCH_DEFAULTS, SETTING_INDEX, ModalityConfig, draw_modality_params, draw_params, missing_mask,
                  generate_modalities, make_core_config, modality_snr_from_config, sample, true_effects, vocab_size)
from .dgp.core import SPLIT_IDS
from .encoders import conditional_cross_cov_spectrum, relevance_r2
from .encoders.dcca import DCCAConfig
from .encoders.dictionary import RawInputConfig
from .encoders.diagnostics import relevance_r2_linear
from .engine import get_profile, load_engine
from .metrics import cate_metrics, subgroup_bias
from .representations import RepConfig, build_representations
from .stats import assert_horizon_inside_followup, horizon_frac_beyond

ROWS_FILE = "rows.jsonl"
UNCACHED_REPS = {"dict"}          # representations too wide to cache or to run the relevance diagnostics on


@dataclass
class BenchConfig:
    n_test: int = BENCH_DEFAULTS["n_test"]
    n_pretrain: int = BENCH_DEFAULTS["n_pretrain"]
    n_train_override: int | None = None          # smoke only; settings define n_train
    rmst_horizon: float = BENCH_DEFAULTS["rmst_horizon"]
    survprob_quantile: float = BENCH_DEFAULTS["survprob_quantile"]
    targets: tuple = BENCH_DEFAULTS["targets"]
    engine_profile: str = "depth"
    arms: tuple = PAPER_ARMS
    reps: RepConfig = field(default_factory=RepConfig)
    n_jobs: int = 1
    seed_base: int = 20261021
    stage1_fit: str = "pretrain+train"            # rows Stage 1 is fitted on; "pretrain" = analysis rows held out
    horizon: float | None = None                  # one fixed horizon for BOTH targets; None = RMST 3.0 / survprob q90


def cell_seed(bcfg: BenchConfig, case_id: int, setting_id: str, rep: int) -> int:
    return int(bcfg.seed_base) + 100_000 * int(case_id) + 1_000 * SETTING_INDEX[str(setting_id).upper()] + int(rep)


def row_key(case_id, setting_id, rep, target, arm) -> str:
    return f"{int(case_id)}|{str(setting_id).upper()}|{int(rep)}|{target}|{arm}"


def load_done(out_dir: Path) -> set[str]:
    f = Path(out_dir) / ROWS_FILE
    done = set()
    if f.exists():
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status") == "ok":
                done.add(row_key(r["case_id"], r["setting_id"], r["rep"], r["target"], r["arm"]))
    return done


def _append_row(out_dir: Path, row: dict):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / ROWS_FILE).open("a") as fh:
        fh.write(json.dumps(row, default=float) + "\n")


def arms_for(bcfg: BenchConfig, setting_id: str, rep: int) -> list[str]:
    """Requested arms that this dataset runs (every arm runs on every dataset)."""
    del setting_id, rep
    unknown = [a for a in bcfg.arms if a not in ARMS]
    if unknown:
        raise KeyError(f"unknown arms {unknown}")
    return list(bcfg.arms)


@dataclass
class Cell:
    case_spec: dict
    setting: dict
    rep: int
    seed: int
    cfg: object
    params: object
    train: object
    test: object
    pretrain: object
    mod_params: object
    mods: dict
    horizons: dict
    truth: dict
    frac_beyond: dict = field(default_factory=dict)
    reps: dict = field(default_factory=dict)
    rep_info: dict = field(default_factory=dict)
    diag: dict = field(default_factory=dict)
    # modality groups (robust family: SWAP / MULTI / MISS); the defaults are the original one-modality-per-group
    z_kinds: tuple = ("tokens",)
    w_kinds: tuple = ("waveform",)
    z_metas: tuple = ({},)
    w_metas: tuple = ({},)
    wmask: dict | None = None             # split -> bool (True = W observed); None = no missingness


def _group(x):
    return list(x) if isinstance(x, tuple) else [x]


def build_cell(case_spec: dict, setting: dict, rep: int, bcfg: BenchConfig) -> Cell:
    seed = cell_seed(bcfg, case_spec["case_id"], setting["setting_id"], rep)
    cfg = make_core_config(case_spec, setting)
    n_train = int(bcfg.n_train_override or setting["n_train"])
    params = draw_params(cfg, seed)
    train = sample(cfg, params, n_train, seed, "train")
    test = sample(cfg, params, int(bcfg.n_test), seed, "test")
    # the pool-size sweep (settings P*) sets its own unlabeled pool size; every other setting uses the bench default
    pretrain = sample(cfg, params, int(setting.get("n_pretrain") or bcfg.n_pretrain), seed, "pretrain")
    snr_z, snr_w = modality_snr_from_config(cfg, setting["snr_scale"])
    mcfg = ModalityConfig(snr_z=snr_z, snr_w=snr_w, v_load=setting["v_load"], u_map=setting["u_map"],
                          noise=setting["noise"], coarsen=setting["coarsen"], p_load=setting["p_load"],
                          style_dim=int(setting.get("style_dim", 0)), style_ratio=float(setting.get("style_ratio", 0.0)),
                          r_in_z=float(setting.get("r_in_z", 0.0)), q_in_w=float(setting.get("q_in_w", 0.0)),
                          aw_load=float(setting.get("aw_load", 0.0)), multi=bool(setting.get("multi", False)))
    mp = draw_modality_params(mcfg, cfg.p_x, seed)
    mods = {}
    for name, s in (("train", train), ("test", test), ("pretrain", pretrain)):
        mods[name] = generate_modalities(s.U, s.X, s.V, mp, seed, SPLIT_IDS[name], P=s.P, R=s.R, Q=s.Q, A=s.A)
    tok_meta = {"vocab": vocab_size(mp), "seq_len": mp.cfg.seq_len}
    kinds = dict(z_kinds=("tokens",), w_kinds=("waveform",), z_metas=(tok_meta,), w_metas=({},))
    if setting.get("multi"):
        kinds = dict(z_kinds=("tokens", "tokens"), w_kinds=("waveform", "identity"),
                     z_metas=(tok_meta, {"vocab": mcfg.med_vocab, "seq_len": mcfg.med_len}), w_metas=({}, {}))
    if setting.get("swap"):            # the waveform plays the treatment-side proxy, the tokens the outcome-side one
        if setting.get("multi"):
            raise ValueError("swap and multi are separate scenarios")
        mods = {k: (w, z) for k, (z, w) in mods.items()}
        kinds = dict(z_kinds=("waveform",), w_kinds=("tokens",), z_metas=({},), w_metas=(tok_meta,))
    wmask = None
    if float(setting.get("w_missing", 0.0)) > 0:
        wmask = {name: missing_mask(s.n, setting["w_missing"], seed, SPLIT_IDS[name])
                 for name, s in (("train", train), ("test", test), ("pretrain", pretrain))}
    horizons, frac = {}, {}
    for t in bcfg.targets:
        if bcfg.horizon is not None:
            # ONE fixed horizon for both scales (the paper's runs); it must lie inside follow-up for both (fix 3-B)
            h = float(bcfg.horizon)
            assert_horizon_inside_followup(train.time, h)
            assert_horizon_inside_followup(test.time, h)
        elif t == "RMST":
            h = float(bcfg.rmst_horizon)
        elif t == "survival.probability":
            h = float(np.quantile(train.time, bcfg.survprob_quantile))
            assert_horizon_inside_followup(train.time, h)      # fix (3-B)
            assert_horizon_inside_followup(test.time, h)
        else:
            raise ValueError(t)
        horizons[t] = h
        frac[t] = {"train": horizon_frac_beyond(train.time, h), "test": horizon_frac_beyond(test.time, h)}
    truth = {(t, nm): true_effects(cfg, s.eta_t0, s.eta_t1, target=t, horizon=h)[2]
             for t, h in horizons.items() for nm, s in (("train", train), ("test", test))}
    return Cell(case_spec, setting, rep, seed, cfg, params, train, test, pretrain, mp, mods, horizons, truth, frac,
                wmask=wmask, **kinds)


def _diag_block(Zt, Wt, s, prefix):
    sp = conditional_cross_cov_spectrum(Zt, Wt, s.X)
    out = {f"{prefix}sigma_min": sp["sigma_min"], f"{prefix}eff_rank": sp["effective_rank"]}
    for lat in ("U", "V", "P"):
        out[f"{prefix}{lat.lower()}_r2_incr"] = relevance_r2(getattr(s, lat), Zt, Wt, s.X)["r2_incremental"]
    out[f"{prefix}u_r2_lin_incr"] = relevance_r2_linear(s.U, Zt, Wt, s.X)      # what a linear q / Cox can use
    return out


def build_reps(cell: Cell, bcfg: BenchConfig, arms, log=print, need=None):
    """need: the representation names to build; None = the ones the survival `arms` read (reps_needed)."""
    need = set(reps_needed(arms) if need is None else need)
    if not need:
        return
    if bcfg.stage1_fit == "pretrain+train":
        rows = ("pretrain", "train")
    elif bcfg.stage1_fit == "pretrain":
        # Stage 1 never sees an analysis row: for the training AND test rows the proxies are fixed
        # functions of their own (Z, W), so exclusion is inherited exactly (proposition P1)
        rows = ("pretrain",)
    else:
        raise ValueError(f"unknown stage1_fit {bcfg.stage1_fit!r}")
    gz = {r: _group(cell.mods[r][0]) for r in rows}
    gw = {r: _group(cell.mods[r][1]) for r in rows}
    cat = lambda parts: parts[0] if len(parts) == 1 else np.concatenate(parts)      # noqa: E731 (one row block: no copy)
    fit = {"Z": [cat([gz[r][k] for r in rows]) for k in range(len(gz[rows[0]]))],
           "W": [cat([gw[r][k] for r in rows]) for k in range(len(gw[rows[0]]))],
           "X": cat([getattr(cell, r).X for r in rows])}
    w_mask = None
    if cell.wmask is not None:
        w_mask = {"fit": cat([cell.wmask[r] for r in rows]), "train": cell.wmask["train"], "test": cell.wmask["test"]}
    splits = {s: (_group(cell.mods[s][0]), _group(cell.mods[s][1])) for s in ("train", "test")}
    reps, info = build_representations(need, fit, splits, bcfg.reps,
                                       z_kind=list(cell.z_kinds), w_kind=list(cell.w_kinds),
                                       z_meta=list(cell.z_metas), w_meta=list(cell.w_metas),
                                       seed=int(cell.seed % 2**31), log=log, w_mask=w_mask)
    info["stage1"] = {"fit": bcfg.stage1_fit, "fit_rows": int(len(fit["X"]))}
    cell.reps, cell.rep_info = reps, info
    for r, splits in reps.items():
        if r in UNCACHED_REPS:             # thousands of columns: no relevance diagnostics
            continue
        cell.diag[r] = _diag_block(*splits["test"], cell.test, "diag_")      # held-out (primary)
        cell.diag[r].update(_diag_block(*splits["train"], cell.train, "diag_train_"))


def _reps_cache_paths(out_dir: Path, cell: Cell, bcfg: BenchConfig, arms, need=None):
    need = reps_needed(arms) if need is None else set(need)
    key = {"reps": stable_config(asdict(bcfg.reps)), "need": sorted(need), "seed": cell.seed,
           "n": [cell.train.n, cell.test.n, cell.pretrain.n]}
    if bcfg.stage1_fit != "pretrain+train":          # only when non-default, so earlier cache keys are unchanged
        key["stage1_fit"] = bcfg.stage1_fit
    tag = hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12]
    base = Path(out_dir) / "reps_cache" / f"c{cell.case_spec['case_id']:02d}_{cell.setting['setting_id']}_r{cell.rep:02d}_{tag}"
    return base.with_suffix(".npz"), base.with_suffix(".json")


def load_or_build_reps(cell: Cell, bcfg: BenchConfig, arms, out_dir: Path, log=print, need=None) -> bool:
    """Representations are cached per dataset so a resumed dataset scores its remaining arms on
    the SAME Stage-1 fit as the arms finished earlier (encoder training is not bit-reproducible
    across sessions on every device).  Returns True when loaded from the cache."""
    need = reps_needed(arms) if need is None else set(need)
    npz, meta = _reps_cache_paths(out_dir, cell, bcfg, arms, need=need)
    # the full dictionary ('dict': thousands of columns x 23,000 rows) is never cached; a dataset that needs it rebuilds
    # Stage 1 on resume (only the arm in flight was lost, so this is rare)
    if npz.exists() and meta.exists() and not (need & UNCACHED_REPS):
        z = np.load(npz)
        m = json.loads(meta.read_text())
        cell.reps = {r: {s: (z[f"{r}__{s}__z"], z[f"{r}__{s}__w"]) for s in ("train", "test")} for r in m["reps"]}
        cell.diag, cell.rep_info = m["diag"], m["rep_info"]
        return True
    build_reps(cell, bcfg, arms, log=log, need=need)
    if cell.reps:
        npz.parent.mkdir(parents=True, exist_ok=True)
        keep = [r for r in cell.reps if r != "_base" and r not in UNCACHED_REPS]
        np.savez_compressed(npz, **{f"{r}__{s}__{k}": cell.reps[r][s][i] for r in keep for s in ("train", "test")
                                    for i, k in ((0, "z"), (1, "w"))})
        meta.write_text(json.dumps({"reps": keep, "diag": cell.diag, "rep_info": cell.rep_info}, default=float))
    return False


def _score(row, prefix, tau, truth, X):
    m = cate_metrics(tau, truth)
    row.update({f"{prefix}{k}": v for k, v in m.items()})
    row.update({f"{prefix}{k}": v for k, v in subgroup_bias(tau, truth, X).items()})
    return m["n_eval"] == len(truth)


def run_cell(case_spec: dict, setting: dict, rep: int, bcfg: BenchConfig, out_dir: Path,
             done: set[str] | None = None, log=print) -> list[dict]:
    out_dir = Path(out_dir)
    done = done if done is not None else load_done(out_dir)
    cid, sid = case_spec["case_id"], setting["setting_id"]
    arms = arms_for(bcfg, sid, rep)
    todo = {a: [t for t in bcfg.targets if row_key(cid, sid, rep, t, a) not in done] for a in arms}
    todo = {a: ts for a, ts in todo.items() if ts}
    if not todo:
        log(f"  dataset case={cid} {sid} rep={rep}: all done")
        return []
    engine = load_engine()
    t_cell = time.time()
    cell = build_cell(case_spec, setting, rep, bcfg)
    t_rep = time.time()
    # the cache key uses the FULL requested arm list so a partially finished dataset reloads
    # exactly the representations its earlier arms used
    from_cache = load_or_build_reps(cell, bcfg, arms, out_dir, log=log)
    rep_seconds = time.time() - t_rep
    base = {"cpf_version": __version__, "engine_commit": engine.commit, "engine_profile": bcfg.engine_profile,
            "case_id": int(cid), "case_slug": case_spec["slug"], "setting_id": sid, "family": setting["family"],
            "rep": int(rep), "seed": int(cell.seed), "n_train": int(cell.train.n), "n_test": int(cell.test.n),
            "n_pretrain": int(cell.pretrain.n), "p_x": int(cell.cfg.p_x), "u_map": setting["u_map"],
            "noise": setting["noise"], "coarsen": setting["coarsen"], "p_load": setting["p_load"],
            "snr_z": cell.mod_params.cfg.snr_z, "snr_w": cell.mod_params.cfg.snr_w, "v_load": setting["v_load"],
            "d_rep": int(bcfg.reps.d), "d_base": int(bcfg.reps.base.d_base), "base_epochs": int(bcfg.reps.base.epochs),
            "head_epochs": int(bcfg.reps.head.epochs), "lambda_spec": float(bcfg.reps.head.lambda_spec),
            "rep_build_seconds": rep_seconds, "reps_from_cache": bool(from_cache), "censor_rate_train": float(1 - cell.train.event.mean()),
            "treated_frac_train": float(cell.train.A.mean()), "inputs": bcfg.reps.inputs}
    dic = cell.rep_info.get("dictionary")
    if dic:                       # raw-input dictionary: the label-free bandwidth / ridge and the dictionary widths
        base.update({"dict_band": dic["band"], "dict_ridge": dic["ridge"], "dict_dim_z": dic["dims"][0],
                     "dict_dim_w": dic["dims"][1]})
    rows = []
    rs = int(cell.seed % 2**31)
    for arm, targets in todo.items():
        spec = ARMS[arm]
        common = dict(base, arm=arm, est=spec["est"], usage=spec["usage"], rep_kind=spec["rep"] or "none")
        if spec["rep"] in cell.diag:
            common.update(cell.diag[spec["rep"]])
        if spec["rep"] in {"pca", "cca", "cca_nox", "infonce"} and "_base" in cell.diag:
            # how much U the frozen 64-d base embedding carried before the 64 -> 8 compression
            common.update({k.replace("diag_", "diag_base_", 1): v for k, v in cell.diag["_base"].items()
                           if k.startswith("diag_") and not k.startswith("diag_train_")})
            common.update({k: v for k, v in cell.rep_info.get("pca", {}).items() if k.startswith("explained")})
        fitted = None
        fit_seconds = None
        for target in targets:
            h = cell.horizons[target]
            row = dict(common, target=target, horizon=h, frac_beyond_h_train=cell.frac_beyond[target]["train"],
                       frac_beyond_h_test=cell.frac_beyond[target]["test"])
            try:
                t0 = time.time()
                if spec["est"] in TARGET_AGNOSTIC:
                    if fitted is None:
                        fitted = make_estimator(arm, target=None, horizon=None, engine_profile=bcfg.engine_profile,
                                                random_state=rs, n_jobs=bcfg.n_jobs)
                        fitted.fit(covariates(arm, cell.train, cell.reps, "train"), cell.train.A, cell.train.time, cell.train.event)
                        fit_seconds = time.time() - t0
                    row["fit_seconds"], row["fit_shared_across_targets"] = fit_seconds, True
                    t1 = time.time()
                    tau_test = fitted.tau(covariates(arm, cell.test, cell.reps, "test"), target=target, horizon=h)
                    tau_train = fitted.tau(covariates(arm, cell.train, cell.reps, "train"), target=target, horizon=h)
                    train_mode = "in_sample"
                else:
                    est = make_estimator(arm, target=target, horizon=h, engine_profile=bcfg.engine_profile,
                                         random_state=rs, n_jobs=bcfg.n_jobs)
                    Ztr, Wtr = proxies(arm, cell.train, cell.reps, "train")
                    Zte, Wte = proxies(arm, cell.test, cell.reps, "test")
                    est.fit(cell.train.X, cell.train.A, cell.train.time, cell.train.event, Ztr, Wtr)
                    row["fit_seconds"], row["fit_shared_across_targets"] = time.time() - t0, False
                    t1 = time.time()
                    tau_test = est.predict(cell.test.X, Wte, Zte, mode="production")
                    if spec["est"] in OOF_SERVABLE:
                        tau_train, train_mode = est.predict(cell.train.X, Wtr, Ztr, mode="oof", training_rows=True), "oof"
                    else:
                        tau_train, train_mode = est.predict(cell.train.X, Wtr, Ztr), "in_sample"
                row["predict_seconds"] = time.time() - t1
                ok_test = _score(row, "test_", tau_test, cell.truth[(target, "test")], cell.test.X)
                prefix = "train_oof_" if train_mode == "oof" else "train_insample_"
                ok_train = _score(row, prefix, tau_train, cell.truth[(target, "train")], cell.train.X)
                row["train_mode"] = train_mode
                row["frac_nonfinite_test"] = float(1 - row["test_n_eval"] / cell.test.n)
                row["status"] = "ok" if (ok_test and ok_train) else "partial"
                log(f"  [{cid:>2}/{sid}/r{rep}] {target:>20s} {arm:<14s} test_rmse={row['test_rmse']:.4f} "
                    f"pearson={row['test_pearson']:.3f} fit={row['fit_seconds']:.0f}s")
            except Exception as e:  # noqa: BLE001 -- one failing arm must not kill the dataset
                row["status"] = "error"
                row["error"] = f"{type(e).__name__}: {e}"
                row["traceback"] = traceback.format_exc()[-2000:]
                log(f"  [{cid:>2}/{sid}/r{rep}] {target:>20s} {arm:<14s} ERROR {row['error']}")
            row["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            _append_row(out_dir, row)
            rows.append(row)
    log(f"  dataset done in {time.time() - t_cell:.0f}s (representations {rep_seconds:.0f}s)")
    return rows


# Fields added after the first runs.  Omitted while at their defaults, so bench configs and reps-cache
# keys written by earlier runs stay identical (a resumed shard refuses ANY config difference).
_LATE_DEFAULTS = {"head_kind": "mlp", "sim": "cosine", "objective": "infonce", "lambda_off": 1.0, "q_kind": "logit",
                  "stage1_fit": "pretrain+train", "horizon": None,
                  "inputs": "embed", "raw": asdict(RawInputConfig()), "dcca": asdict(DCCAConfig())}


def stable_config(d):
    if isinstance(d, dict):
        return {k: stable_config(v) for k, v in d.items() if not (k in _LATE_DEFAULTS and v == _LATE_DEFAULTS[k])}
    return d


def bench_config_to_dict(bcfg: BenchConfig) -> dict:
    d = asdict(bcfg)
    d["engine"] = asdict(get_profile(bcfg.engine_profile))
    return stable_config(d)
