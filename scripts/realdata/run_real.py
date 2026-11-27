#!/usr/bin/env python3
"""Real-data benchmark of CPF: real treatment and real survival, compared with randomized-trial answers.

Stage 1 is fitted once on the bundle's pool, and every arm is then fitted on all analysis rows.  Reported: ATE / ATT
with a bootstrap interval (Dirichlet weights + out-of-fold serving for NC-CSF-engine arms, i.i.d. otherwise), the
unadjusted Kaplan-Meier difference and X-only AIPW / TMLE.  Output: results/realdata/bench_<bundle>[_<tab>][_<endpoint>]
_<x>_d<d>[_raw]/headline.json (aggregates); the per-row point and bootstrap fits stay next to it.

    python scripts/realdata/run_real.py benchmark --bundle mimic_af --arms real --inputs raw --n-boot 250
    python scripts/realdata/run_real.py benchmark --bundle mimic_af --endpoint stroke --arms real --inputs raw --n-boot 250
  conventional NC-CSF with hand-picked tabular proxies (bundle arrays ana_Ztab__<v> / ana_Wtab__<v>; no Stage 1):
    python scripts/realdata/run_real.py benchmark --bundle mimic_af --tab-version t1 --n-boot 250
    python scripts/realdata/run_real.py benchmark --bundle nhanes_statin_tab --tab-version t3 --n-boot 250
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cpf import stats as S                                                   # noqa: E402
from cpf.arms import ARM_PRESETS, ARMS, LEARNED, REAL_ARMS, TARGET_AGNOSTIC  # noqa: E402
from cpf.encoders import conditional_cross_cov_spectrum                      # noqa: E402
from cpf.engine import r_grf_available, verify_engine                       # noqa: E402
from cpf.realdata.inference import Data, fit_point_and_boot, summarize, write_text_atomic  # noqa: E402
from cpf.paths import results_root                                           # noqa: E402
from cpf.realdata.common import load_bundle  # noqa: E402
from cpf.representations import RepConfig, build_representations            # noqa: E402

TARGETS = ("RMST", "survival.probability")
BENCH_ARMS = REAL_ARMS           # the default arm set; nccsf_tabular when --tab-version is given
PRESETS = ARM_PRESETS


def resolve_arms(spec, default) -> list:
    if not spec:
        return list(default)
    arms = list(PRESETS.get(spec.strip(), spec.split()))
    bad = [a for a in arms if a not in ARMS]
    if bad:
        raise SystemExit(f"unknown arms {bad}")
    if any(ARMS[a]["est"] == "grf" for a in arms) and not r_grf_available():
        raise SystemExit("grf arms need Rscript + grf (install.packages('grf') in R)")
    return arms


def log(m):
    print(m, flush=True)


def raw_extras(bundle: dict, man: dict, inputs: str):
    """inputs = raw: the bundle's raw tabular matrices (pool_Zraw / ana_Zraw, pool_Wraw / ana_Wraw) for the dictionary.
    Token and waveform modalities are featurised from the modality itself; a TABULAR modality (a precomputed summary,
    e.g. a precomputed text embedding) needs its raw matrix in the bundle, otherwise
    the raw run would silently be the summary-only run -- refused."""
    if inputs != "raw":
        return None
    side = {}
    for s in ("Z", "W"):
        kind = man[f"{s.lower()}_kind"]
        has = f"pool_{s}raw" in bundle and f"ana_{s}raw" in bundle
        if kind in ("tabular", "identity") and not has:
            raise SystemExit(f"--inputs raw: bundle has a tabular {s} modality but no pool_{s}raw / ana_{s}raw arrays; "
                             f"build the bundle with its raw arrays (scripts/realdata/prepare.py)")
        side[s] = (bundle[f"pool_{s}raw"], bundle[f"ana_{s}raw"]) if has else (None, None)
    return {"fit": ([side["Z"][0]], [side["W"][0]]), "all": ([side["Z"][1]], [side["W"][1]])}


def stage1(bundle: dict, man: dict, arms, args, out: Path) -> tuple[dict, dict]:
    """Fit Stage 1 on the pool once and transform every analysis row (cached in out/stage1_reps.npz)."""
    need = sorted({ARMS[a]["rep"] for a in arms if ARMS[a]["rep"] in LEARNED})
    if not need:                                   # e.g. nccsf_tabular / X-only arms: no learned representation
        return {}, {}
    f = out / "stage1_reps.npz"
    if f.exists():
        prev = json.loads((out / "stage1.json").read_text()) if (out / "stage1.json").exists() else {}
        if prev.get("inputs", "embed") != args.inputs:
            raise SystemExit(f"{out} holds a Stage 1 built with inputs={prev.get('inputs', 'embed')}; use a new --out")
        z = np.load(f)
        reps = {r: (z[f"{r}__z"], z[f"{r}__w"]) for r in sorted({k.rsplit("__", 1)[0] for k in z.files})}
        if set(need) <= set(reps):
            log(f"stage 1: reloaded {sorted(reps)}")
            return reps, prev
    rcfg = RepConfig(d=int(args.d), inputs=args.inputs)
    rcfg = replace(rcfg, base=replace(rcfg.base, epochs=args.base_epochs, device=args.device),
                   head=replace(rcfg.head, device=args.device))
    if man.get("raw_input"):                       # bundle-specific dictionary grid (e.g. the 12-lead ECG of mimic_af)
        rcfg = replace(rcfg, raw=replace(rcfg.raw, **{k: tuple(v) if isinstance(v, list) else v
                                                      for k, v in man["raw_input"].items()}))
    t0 = time.time()
    reps, info = build_representations(set(need), {"Z": bundle["pool_Z"], "W": bundle["pool_W"], "X": bundle["pool_X"]},
                                       {"all": (bundle["ana_Z"], bundle["ana_W"])}, rcfg,
                                       z_kind=man["z_kind"], w_kind=man["w_kind"], z_meta=man["z_meta"] or None,
                                       w_meta=man["w_meta"] or None, seed=args.seed, log=log,
                                       extra_raw=raw_extras(bundle, man, args.inputs))
    out_reps = {r: v["all"] for r, v in reps.items() if r != "_base"}
    np.savez_compressed(f, **{f"{r}__{k}": v[i] for r, v in out_reps.items() for i, k in ((0, "z"), (1, "w"))})
    info = {"reps": info, "seconds": time.time() - t0, "n_pool": int(len(bundle["pool_X"]))}
    if args.inputs != "embed":                     # only when non-default: earlier stage1.json files stay comparable
        info["inputs"] = args.inputs
    if man.get("raw_input"):
        info["raw_input"] = man["raw_input"]
    (out / "stage1.json").write_text(json.dumps(info, indent=2, default=float))
    log(f"stage 1 on {len(bundle['pool_X'])} pool rows: {sorted(out_reps)} ({info['seconds']:.0f}s)")
    return out_reps, info


def x_matrix(bundle, man, variant: str):
    """main = every stored column except the sensitivity-only ones (x_sensitivity_add);
    sens = main + x_sensitivity_add - x_sensitivity_drop (NHANES adds self-rated health)."""
    cols = list(man["x_cols"])
    add, drop = set(man.get("x_sensitivity_add", [])), set(man.get("x_sensitivity_drop", []))
    keep = [c for c in cols if c not in add] if variant == "main" else [c for c in cols if c not in drop]
    return np.asarray(bundle["ana_X"], float)[:, [cols.index(c) for c in keep]], keep


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
def group_summary(tau_point, reps_b, groups: dict):
    out = {}
    for g, lab in groups.items():
        lab = np.asarray(lab)
        m1, m0 = lab == 1, lab == 0
        if m1.sum() < 5 or m0.sum() < 5:
            continue
        d = {"n1": int(m1.sum()), "n0": int(m0.sum()), "mean_tau_g1": float(tau_point[m1].mean()),
             "mean_tau_g0": float(tau_point[m0].mean()), "diff_g1_minus_g0": float(tau_point[m1].mean() - tau_point[m0].mean())}
        if len(reps_b) >= 20:
            diffs = reps_b[:, m1].mean(1) - reps_b[:, m0].mean(1)
            d["diff_ci_percentile"] = S.percentile_ci(diffs)
        out[g] = d
    return out


def run_benchmark(args) -> int:
    bundle, man = load_bundle(args.bundle)
    if man["kind"] != "benchmark":
        raise SystemExit(f"{args.bundle} is a {man['kind']} bundle")
    arms = resolve_arms(args.arms, ("nccsf_tabular",) if args.tab_version else BENCH_ARMS)
    if "nccsf_oracle" in arms:
        raise SystemExit("no oracle on real data")
    X, x_cols = x_matrix(bundle, man, args.x_variant)
    A = np.asarray(bundle["ana_A"], int); T = np.asarray(bundle["ana_time"], float); E = np.asarray(bundle["ana_event"], int)
    h = float(args.horizon or man["horizon_default"])
    benchmark = man.get("benchmark")
    if args.endpoint:                              # a secondary endpoint stored in the bundle (mimic_af: stroke)
        if f"ana_time__{args.endpoint}" not in bundle or args.endpoint not in man.get("endpoints", {}):
            raise SystemExit(f"--endpoint {args.endpoint}: bundle has no ana_time__{args.endpoint} / endpoints entry")
        ep = man["endpoints"][args.endpoint]
        T = np.asarray(bundle[f"ana_time__{args.endpoint}"], float)
        E = np.asarray(bundle[f"ana_event__{args.endpoint}"], int)
        h = float(args.horizon or ep["horizon_default"])
        benchmark = ep.get("benchmark")
    ztab = wtab = None
    if args.tab_version:
        v = args.tab_version
        if f"ana_Ztab__{v}" not in bundle or args.x_variant != "main":
            raise SystemExit(f"--tab-version {v}: needs ana_Ztab__{v} in the bundle (scripts/realdata/prepare.py *_tab; mimic_af holds its own) "
                             f"and --x-variant main (the sensitivity X holds self-rated health, a W candidate)")
        ztab, wtab = np.asarray(bundle[f"ana_Ztab__{v}"], float), np.asarray(bundle[f"ana_Wtab__{v}"], float)
    elif any(ARMS[a]["rep"] == "tabular" for a in arms):
        raise SystemExit("nccsf_tabular needs --tab-version")
    groups = {k.split("__", 1)[1]: bundle[k] for k in bundle if k.startswith("ana_G__")}
    if args.max_n and len(A) > args.max_n:
        idx = np.sort(np.random.default_rng(args.seed).choice(len(A), args.max_n, replace=False))
    else:
        idx = np.arange(len(A))
    tag = (f"_{args.tab_version}" if args.tab_version else "") + (f"_{args.endpoint}" if args.endpoint else "")
    name = f"bench_{args.bundle}{tag}_{args.x_variant}_d{args.d}" + ("_raw" if args.inputs == "raw" else "")
    out = Path(args.out) if args.out else results_root() / "realdata" / name
    out.mkdir(parents=True, exist_ok=True)
    spec = {"bundle": args.bundle, "x_variant": args.x_variant, "x_cols": x_cols, "horizon": h, "max_n": args.max_n, "d": args.d,
            "seed": args.seed, "engine_profile": args.engine_profile, "base_epochs": args.base_epochs,
            "rows_sha1": hashlib.sha1(np.asarray(bundle["ana_ids"])[idx].astype(str).tobytes()).hexdigest()}
    if args.inputs != "embed":                     # only when non-default: run_spec.json of earlier runs stays valid
        spec["inputs"] = args.inputs
    if args.tab_version:
        spec["tab_version"] = {"version": args.tab_version, **man["tab_versions"][args.tab_version]}
    if args.endpoint:
        spec["endpoint"] = args.endpoint
    sp = out / "run_spec.json"
    if sp.exists() and json.loads(sp.read_text()) != spec:
        raise SystemExit(f"{out} was produced under a different run spec; use a new --out")
    write_text_atomic(sp, json.dumps(spec, indent=2))
    reps, _ = stage1(bundle, man, arms, args, out)
    X, A, T, E = X[idx], A[idx], T[idx], E[idx]
    groups = {k: v[idx] for k, v in groups.items()}
    frac = S.assert_horizon_inside_followup(T, h)
    log(f"{args.bundle} ({args.x_variant} X: {len(x_cols)} cols): n={len(A)} treated={A.sum()} events={E.sum()} "
        f"h={h:g} {man.get('time_unit', '')}, beyond h {frac:.1%}")
    spectrum = {r: conditional_cross_cov_spectrum(z[idx], w[idx], X) for r, (z, w) in reps.items()}
    d = Data(X, A, T, E, {r: {"all": (z[idx], w[idx])} for r, (z, w) in reps.items()},
             None if ztab is None else ztab[idx], None if wtab is None else wtab[idx])
    results = []
    targets = [t for t in TARGETS if t in args.targets.split()]
    if not targets:
        raise SystemExit(f"--targets {args.targets!r}: none of {TARGETS}")
    for target in targets:
        for arm in arms:
            od = out / target.replace(".", "_") / arm
            # RSF: point estimate only unless --boot-all (every replicate is a full refit)
            n_boot = args.n_boot if (ARMS[arm]["est"] not in TARGET_AGNOSTIC or args.boot_all) else 0
            log(f"[{target}/{arm}] point fit + {n_boot} replicates")
            tau_point, reps_b, mode, scheme = fit_point_and_boot(arm, target, h, d, args, n_boot=n_boot, out_dir=od, log=log)
            res = summarize(tau_point, reps_b, target=target, horizon=h, time_=T, event=E, A=A, label=arm)
            res.update({"prediction_mode": mode, "bootstrap": scheme if n_boot else "none", "usage": ARMS[arm]["usage"],
                        "rep_kind": ARMS[arm]["rep"] or "none", "groups": group_summary(tau_point, reps_b, groups)})
            if ARMS[arm]["rep"] in spectrum:
                res["sigma_min"] = spectrum[ARMS[arm]["rep"]]["sigma_min"]
            results.append(res)
            log(f"  -> ATE={res['ate']:+.4f} " + (f"CI={np.round(res['ci_percentile'], 4).tolist()}" if "ci_percentile" in res else ""))
        if target == "survival.probability":
            nv = S.naive_surv_diff_ci(T, E, A, h)
            results.append({"arm": "naive_km", "target": target, "horizon": h, "ate": nv["ate"], "se": nv["se"],
                            "ci_percentile": nv["ci"], "ci_kind": "greenwood"})
            try:
                ai, tm = S.aipw_risk_ate(X, A, T, E, h), S.tmle_risk_ate(X, A, T, E, h)
                # risk = 1 - survival: report on the survival scale too, so every row reads the same way
                results += [{"arm": "aipw_x", "target": target, "horizon": h, "ate": -ai["risk_ate"], "se": ai["se"],
                             "ci_percentile": [-ai["ci"][1], -ai["ci"][0]]},
                            {"arm": "tmle_x", "target": target, "horizon": h, "ate": -tm["risk_ate"], "se": tm["se"],
                             "ci_percentile": [-tm["ci"][1], -tm["ci"][0]]}]
            except Exception as e:  # noqa: BLE001
                log(f"AIPW/TMLE failed: {e}")
    payload = {"spec": spec, "benchmark": benchmark, "results": results}
    (out / "headline.json").write_text(json.dumps(payload, indent=2, default=float))
    flat = pd.DataFrame([{k: v for k, v in r.items() if k != "groups"} for r in results])
    flat.to_csv(out / "headline.csv", index=False)
    log("\n" + flat[[c for c in ("arm", "target", "ate", "ci_percentile", "att") if c in flat]].to_string(index=False))
    log(f"benchmark: {benchmark}")
    log(f"written {out / 'headline.json'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("benchmark")
    p.add_argument("--bundle", required=True)
    p.add_argument("--arms", default=None, help="space-separated arms or a preset (real); default = the real-data set")
    p.add_argument("--engine-profile", default="depth")
    p.add_argument("--base-epochs", type=int, default=20)
    p.add_argument("--device", default="cpu")
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--seed", type=int, default=20261024)
    p.add_argument("--max-n", type=int, default=None, help="subsample analysis rows (quick checks only)")
    p.add_argument("--d", type=int, default=8, help="proxy dimension per modality (8 = the synthetic benchmark)")
    p.add_argument("--out", default=None)
    p.add_argument("--inputs", default="embed", choices=["embed", "raw"],
                   help="Stage-1 inputs: base embeddings (embed) or the raw-input dictionary (raw; cpf.encoders.dictionary)")
    p.add_argument("--x-variant", choices=["main", "sens"], default="main")
    p.add_argument("--horizon", type=float, default=None)
    p.add_argument("--n-boot", type=int, default=250)
    p.add_argument("--boot-all", action="store_true", help="also bootstrap the RSF arms (slow)")
    p.add_argument("--targets", default=" ".join(TARGETS),
                   help="estimand scales to run (default both); one scale per task splits a long bootstrap in two")
    p.add_argument("--tab-version", default=None,
                   help="hand-picked tabular proxies of the bundle (t1..t5 in mimic_af, t1..t4 in nhanes_*_tab; "
                        "arm nccsf_tabular)")
    p.add_argument("--endpoint", default=None,
                   help="a secondary endpoint of the bundle (arrays ana_time__<name> / ana_event__<name> and "
                        "manifest endpoints.<name>; mimic_af: stroke).  Default = the bundle's primary outcome")
    p.add_argument("--boot-range", default=None, metavar="LO:HI",
                   help="fit only replicates LO..HI-1 (one chunk of a split bootstrap; finished replicates are "
                        "reloaded).  The headline job runs without it once every chunk is done")
    args = ap.parse_args()
    if args.boot_range:
        lo, hi = (int(v) for v in args.boot_range.split(":"))
        if not 0 <= lo < hi:
            raise SystemExit(f"--boot-range {args.boot_range!r}: need 0 <= LO < HI")
        args.boot_range = (lo, hi)
    verify_engine()
    return run_benchmark(args)


if __name__ == "__main__":
    raise SystemExit(main())
