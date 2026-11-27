#!/usr/bin/env python3
"""One shard of the non-survival benchmark (continuous and binary outcomes) (resumable; SLURM-array friendly).

The dataset list is cpf.dgp.grid.experiment_plan('general') = 640 datasets (the survival paper's datasets with the
outcome replaced by a continuous and a binary one).  Shard i of N takes datasets with index % N == i (N must be the
ORIGINAL array size).  Stage 1 is the paper's (raw-input dictionary, fitted on the unlabeled pool only) and is cached
per dataset, so a resumed dataset scores its remaining arms on the same proxies.

  python scripts/run_general_shard.py --plan general --shard-index 0 --n-shards 320 --out results/general/shard_000
  python scripts/run_general_shard.py --cases 1 --settings S8 --reps 1 --smoke --out results/general_smoke
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cpf.bench import load_done, stable_config                                  # noqa: E402
from cpf.dgp import GENERAL_SETTINGS, OUTCOME_KINDS, case_by_id, experiment_plan, setting_by_id  # noqa: E402
from cpf.general import (GENERAL_ARMS, GENERAL_PRESETS, GeneralConfig, general_config_to_dict,  # noqa: E402
                         load_noncensored, run_general_cell)
from cpf.paths import results_root                                              # noqa: E402
from cpf.representations import RepConfig                                       # noqa: E402


def custom_plan(cases, settings, reps, rep_start):
    cs = [int(x) for x in str(cases).replace(",", " ").split()]
    ss = list(GENERAL_SETTINGS) if settings in (None, "all") else \
        [setting_by_id(x)["setting_id"] for x in str(settings).replace(",", " ").split()]
    return [(c, s, r) for c in cs for s in ss for r in range(rep_start, rep_start + reps)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default=None, choices=["general", "dsweep"],
                    help="named dataset list (overrides --cases/--settings/--reps); dsweep = 6 strong cases x {S8, D} x 10 "
                         "(the raw-vs-compressed runs)")
    ap.add_argument("--cases", default="1")
    ap.add_argument("--settings", default="all")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--rep-start", type=int, default=0)
    ap.add_argument("--shard-index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--n-shards", type=int, default=None)
    ap.add_argument("--arms", default="general", help=f"preset ({' | '.join(GENERAL_PRESETS)}) or space-separated arms")
    ap.add_argument("--outcomes", default=" ".join(OUTCOME_KINDS))
    ap.add_argument("--engine-profile", default="depth", choices=["depth", "paper", "smoke"])
    ap.add_argument("--inputs", default="raw", choices=["embed", "raw"], help="Stage-1 inputs (paper: raw)")
    ap.add_argument("--stage1-fit", default="pretrain", choices=["pretrain", "pretrain+train"], help="paper: pretrain")
    ap.add_argument("--base-epochs", type=int, default=None)
    ap.add_argument("--n-test", type=int, default=None)
    ap.add_argument("--n-pretrain", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-jobs", type=int, default=1, help="forest threads per fit (keep 1 on 1-2 cpu SLURM tasks)")
    ap.add_argument("--out", default=None, help="output dir (default results/general/shard_XXX)")
    ap.add_argument("--smoke", action="store_true", help="tiny sizes + smoke engine profile")
    ap.add_argument("--force-resume", action="store_true", help="append to an output dir whose config differs (NOT recommended)")
    args = ap.parse_args()

    if args.n_shards is None:
        env = os.environ.get("N_SHARDS")
        if os.environ.get("SLURM_ARRAY_TASK_ID") is not None and not env:
            raise SystemExit("running under a SLURM array without N_SHARDS: pass --n-shards = ORIGINAL array size")
        args.n_shards = int(env or 1)
    load_noncensored()                                   # the vendored, patched non-censored model must be importable
    arms = GENERAL_PRESETS.get(args.arms.strip()) or tuple(args.arms.split())
    unknown = [a for a in arms if a not in GENERAL_ARMS]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; known: {sorted(GENERAL_ARMS)}")
    outcomes = tuple(args.outcomes.split())
    if set(outcomes) - set(OUTCOME_KINDS):
        raise SystemExit(f"unknown outcomes {sorted(set(outcomes) - set(OUTCOME_KINDS))}; known: {OUTCOME_KINDS}")

    reps = RepConfig(inputs=args.inputs)
    if args.base_epochs is not None:
        reps = replace(reps, base=replace(reps.base, epochs=args.base_epochs))
    reps = replace(reps, base=replace(reps.base, device=args.device), head=replace(reps.head, device=args.device))
    gcfg = GeneralConfig(engine_profile=args.engine_profile, arms=arms, outcomes=outcomes, reps=reps,
                         n_jobs=args.n_jobs, stage1_fit=args.stage1_fit)
    if args.smoke:
        gcfg = replace(gcfg, n_train_override=600, n_test=800, n_pretrain=600, engine_profile="smoke",
                       reps=replace(reps, base=replace(reps.base, epochs=2)))
    for k, v in (("n_test", args.n_test), ("n_pretrain", args.n_pretrain)):
        if v is not None:
            gcfg = replace(gcfg, **{k: int(v)})

    cells = experiment_plan(args.plan) if args.plan else custom_plan(args.cases, args.settings, args.reps, args.rep_start)
    mine = [cell for i, cell in enumerate(cells) if i % args.n_shards == args.shard_index]
    out = Path(args.out) if args.out else results_root() / "general" / f"shard_{args.shard_index:03d}"
    out.mkdir(parents=True, exist_ok=True)
    cfg_now = general_config_to_dict(gcfg)
    cfg_now["plan"] = args.plan or "custom"
    cfg_path = out / "general_config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        old["reps"] = stable_config(old.get("reps", {}))
        diff = {k: (old.get(k), v) for k, v in cfg_now.items()
                if json.dumps(old.get(k), sort_keys=True, default=str) != json.dumps(v, sort_keys=True, default=str)}
        if diff and not args.force_resume:
            raise SystemExit(f"{out} holds rows from a DIFFERENT config; refusing to append.\n  differing fields: "
                             + "; ".join(f"{k}: {a!r} -> {b!r}" for k, (a, b) in diff.items())
                             + "\n  use a new --out, or --force-resume if you really mean it")
    cfg_path.write_text(json.dumps(cfg_now, indent=2, default=str))
    (out / "shard_cells.json").write_text(json.dumps({"shard_index": args.shard_index, "n_shards": args.n_shards,
                                                      "cells": mine}, indent=0))
    done = load_done(out)
    print(f"shard {args.shard_index}/{args.n_shards}: {len(mine)} of {len(cells)} datasets -> {out}  (done rows: {len(done)})",
          flush=True)
    t0 = time.time()
    for i, (c, s, r) in enumerate(mine):
        print(f"[{i + 1}/{len(mine)}] case {c} {s} rep {r}  (elapsed {(time.time() - t0) / 60:.1f} min)", flush=True)
        run_general_cell(case_by_id(c), setting_by_id(s), r, gcfg, out, done=done, log=lambda m: print(m, flush=True))
        done = load_done(out)
    print(f"shard finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
