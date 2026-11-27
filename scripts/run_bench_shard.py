#!/usr/bin/env python3
"""Run one shard of the CPF synthetic benchmark (resumable; SLURM-array friendly).

The dataset list is cpf.dgp.grid.experiment_plan(--plan).  Shard i of N takes the datasets with index % N == i
(N must be the ORIGINAL array size).  Every row goes to <out>/rows.jsonl; finished rows are skipped on resume, and a
shard refuses to append under a different bench config.

  python scripts/run_bench_shard.py --plan main --arms paper --stage1-fit pretrain --horizon 0.75 --inputs raw \
      --skip-settings ZY:AW:HNIS --shard-index 0 --n-shards 15 --out results/bench_paper_raw/shard_000
  python scripts/run_bench_shard.py --cases 1 --settings D --reps 1 --smoke --out results/smoke
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cpf.arms import ARM_PRESETS, ARMS, INPUT_FREE_ARMS, PAPER_ARMS  # noqa: E402
from cpf.bench import BenchConfig, bench_config_to_dict, load_done, run_cell, stable_config  # noqa: E402
from cpf.dgp import CASE_SPECS, SETTINGS, case_by_id, experiment_plan, setting_by_id  # noqa: E402
from cpf.engine import r_grf_available, verify_engine                       # noqa: E402
from cpf.paths import results_root                                          # noqa: E402
from cpf.representations import RepConfig                                   # noqa: E402


def custom_plan(cases, settings, reps, rep_start):
    cs = [c["case_id"] for c in CASE_SPECS] if cases in (None, "all") else [int(x) for x in str(cases).replace(",", " ").split()]
    ss = [s["setting_id"] for s in SETTINGS] if settings in (None, "all") else [setting_by_id(x)["setting_id"] for x in str(settings).replace(",", " ").split()]
    return [(c, s, r) for c in cs for s in ss for r in range(rep_start, rep_start + reps)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default=None, choices=["main", "scale_n", "scale_x", "style_sweep", "pool_sweep", "dsweep", "paper11"],
                    help="named dataset list (overrides --cases/--settings/--reps)")
    ap.add_argument("--skip-settings", default="",
                    help="settings whose datasets this shard skips (space / comma / colon separated, e.g. ZY:AW:HNIS); "
                         "the shard's dataset list and N_SHARDS mapping are unchanged")
    ap.add_argument("--cases", default="all")
    ap.add_argument("--settings", default="all")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--rep-start", type=int, default=0)
    ap.add_argument("--shard-index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--n-shards", type=int, default=None)
    ap.add_argument("--arms", default="paper",
                    help="space-separated arms, or a preset of cpf.arms.ARM_PRESETS: " + " | ".join(ARM_PRESETS))
    ap.add_argument("--targets", default="RMST survival.probability")
    ap.add_argument("--engine-profile", default="depth", choices=["depth", "depth_qhgb", "paper", "smoke"])
    ap.add_argument("--base-epochs", type=int, default=None)
    ap.add_argument("--head-epochs", type=int, default=None)
    ap.add_argument("--n-test", type=int, default=None)
    ap.add_argument("--n-pretrain", type=int, default=None)
    ap.add_argument("--stage1-fit", default="pretrain+train", choices=["pretrain+train", "pretrain"],
                    help="rows Stage 1 (encoders + head) is fitted on. 'pretrain' keeps every analysis row out of "
                         "Stage 1, so the learned proxies are FIXED functions for them (proposition P1 exactly)")
    ap.add_argument("--horizon", type=float, default=None,
                    help="ONE fixed horizon for both targets (main runs: 0.75). Default: RMST 3.0 and survprob at the "
                         "q90 of observed training times (the NC-CSF paper's choice)")
    ap.add_argument("--d", type=int, default=None, help="proxy dimension per modality (default 8); sensitivity run S-d")
    ap.add_argument("--inputs", default="embed", choices=["embed", "raw"],
                    help="what every representation reads: the base embeddings (embed) or the "
                         "raw-input dictionary [embedding | token one-hot / waveform spectrum] (raw; cpf.encoders.dictionary)")
    ap.add_argument("--reuse-from", default=None,
                    help="results root of an earlier embed run with the SAME plan, N_SHARDS and seeds (e.g. results/bench_paper): "
                         "rows of --reuse-arms finished there are not recomputed here")
    ap.add_argument("--reuse-arms", default=" ".join(INPUT_FREE_ARMS),
                    help="arms eligible for reuse; only input-free arms (X only / true U) are allowed")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-jobs", type=int, default=1, help="forest threads per fit (keep 1 on 1-cpu SLURM tasks)")
    ap.add_argument("--out", default=None, help="output dir (default results/bench/shard_XXX)")
    ap.add_argument("--smoke", action="store_true", help="tiny sizes + smoke engine profile")
    ap.add_argument("--force-resume", action="store_true", help="append to an output dir whose bench_config differs (NOT recommended)")
    args = ap.parse_args()

    if args.n_shards is None:
        env = os.environ.get("N_SHARDS") or os.environ.get("CPF_N_SHARDS")
        if os.environ.get("SLURM_ARRAY_TASK_ID") is not None and not env:
            raise SystemExit("running under a SLURM array without N_SHARDS: pass --n-shards = ORIGINAL array size")
        args.n_shards = int(env or 1)
    verify_engine()
    arms = ARM_PRESETS.get(args.arms.strip(), None) or tuple(args.arms.split())
    unknown = [a for a in arms if a not in ARMS]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; known: {sorted(ARMS)}")
    if any(ARMS[a]["est"] == "grf" for a in arms) and not r_grf_available():
        raise SystemExit("grf arms requested but Rscript + grf is unavailable (install.packages('grf') in R)")

    reps = RepConfig()
    if args.base_epochs is not None:
        reps = replace(reps, base=replace(reps.base, epochs=args.base_epochs))
    if args.head_epochs is not None:
        reps = replace(reps, head=replace(reps.head, epochs=args.head_epochs))
    reps = replace(reps, base=replace(reps.base, device=args.device), head=replace(reps.head, device=args.device))
    if args.d is not None:
        reps = replace(reps, d=int(args.d))
    reps = replace(reps, inputs=args.inputs)
    bcfg = BenchConfig(engine_profile=args.engine_profile, arms=arms, targets=tuple(args.targets.split()),
                       n_jobs=args.n_jobs, reps=reps, stage1_fit=args.stage1_fit, horizon=args.horizon)
    if args.smoke:
        bcfg = replace(bcfg, n_train_override=400, n_test=600, n_pretrain=500, engine_profile="smoke",
                       reps=replace(reps, base=replace(reps.base, epochs=2), head=replace(reps.head, epochs=3)))
    for k, v in (("n_test", args.n_test), ("n_pretrain", args.n_pretrain)):
        if v is not None:
            bcfg = replace(bcfg, **{k: int(v)})

    cells = experiment_plan(args.plan) if args.plan else custom_plan(args.cases, args.settings, args.reps, args.rep_start)
    mine = [cell for i, cell in enumerate(cells) if i % args.n_shards == args.shard_index]
    out = Path(args.out) if args.out else results_root() / "bench" / f"shard_{args.shard_index:03d}"
    out.mkdir(parents=True, exist_ok=True)
    cfg_now = bench_config_to_dict(bcfg)
    cfg_now["plan"] = args.plan or "custom"
    cfg_path = out / "bench_config.json"
    if cfg_path.exists():
        old = stable_config(json.loads(cfg_path.read_text()))
        diff = {k: (old.get(k), v) for k, v in cfg_now.items()
                if json.dumps(old.get(k), sort_keys=True, default=str) != json.dumps(v, sort_keys=True, default=str)}
        if diff and not args.force_resume:
            raise SystemExit(f"{out} holds rows from a DIFFERENT bench config; refusing to append.\n  differing fields: "
                             + "; ".join(f"{k}: {a!r} -> {b!r}" for k, (a, b) in diff.items())
                             + "\n  use a new --out, or --force-resume if you really mean it")
    cfg_path.write_text(json.dumps(cfg_now, indent=2, default=str))
    (out / "shard_cells.json").write_text(json.dumps({"shard_index": args.shard_index, "n_shards": args.n_shards,
                                                      "cells": mine}, indent=0))
    reuse = set()
    if args.reuse_from:
        ra = set(args.reuse_arms.split())
        if ra - set(INPUT_FREE_ARMS):
            raise SystemExit(f"--reuse-arms {sorted(ra - set(INPUT_FREE_ARMS))} read learned proxies; only {INPUT_FREE_ARMS} may be reused")
        src = Path(args.reuse_from) / out.name
        sc = src / "shard_cells.json"
        if not sc.exists() or [tuple(c) for c in json.loads(sc.read_text())["cells"]] != [tuple(c) for c in mine]:
            raise SystemExit(f"{src} does not hold the same datasets as this shard (plan / N_SHARDS differ); cannot reuse")
        reuse = {k for k in load_done(src) if k.split("|")[4] in ra}
    done = load_done(out) | reuse
    print(f"shard {args.shard_index}/{args.n_shards}: {len(mine)} of {len(cells)} datasets -> {out}  (done rows: {len(done)}, "
          f"reused from {args.reuse_from}: {len(reuse)})", flush=True)
    t0 = time.time()
    skip = {x.upper() for x in re.split(r"[\s,:]+", args.skip_settings) if x}
    for i, (c, s, r) in enumerate(mine):
        if str(s).upper() in skip:
            print(f"[{i + 1}/{len(mine)}] case {c} {s} rep {r}  skipped (--skip-settings)", flush=True)
            continue
        print(f"[{i + 1}/{len(mine)}] case {c} {s} rep {r}  (elapsed {(time.time() - t0) / 60:.1f} min)", flush=True)
        run_cell(case_by_id(c), setting_by_id(s), r, bcfg, out, done=done, log=lambda m: print(m, flush=True))
        done = load_done(out) | reuse
    print(f"shard finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
