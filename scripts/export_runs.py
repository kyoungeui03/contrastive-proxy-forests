#!/usr/bin/env python3
"""Export the per-dataset metrics of finished runs to compact files, one per run: <out>/<run>.csv.gz.

    python scripts/export_runs.py --root results --out paper/runs bench_paper_raw general_main

One row per (dataset, target, arm): the CATE metrics on the 20,000 held-out test rows against the true individual
effects, the linear R^2 of U carried by the proxies, and the settings that vary across runs.  Only finished rows of
the arms in the registries (cpf.arms.ARMS, cpf.general.GENERAL_ARMS) are kept; --settings restricts the settings.
The report scripts read these files when a run's shards are absent (--root paper).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpf.arms import ARMS  # noqa: E402
from cpf.general import GENERAL_ARMS  # noqa: E402

KEY = ["case_id", "setting_id", "rep", "target", "arm"]
COLS = KEY + ["status", "test_rmse", "test_mae", "test_bias", "test_pearson", "test_sign_acc", "test_ate_abs_err",
              "diag_u_r2_lin_incr", "n_train", "n_pretrain", "p_x", "d_rep", "inputs", "horizon", "fit_seconds",
              "round", "outcome"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("paper/runs"))
    ap.add_argument("--settings", default="", help="keep only these settings (space / comma separated); default all")
    ap.add_argument("--rename", default="", help="space-separated run=name pairs: write <root>/<run> as <out>/<name>.csv.gz")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    keep_arms = set(ARMS) | set(GENERAL_ARMS)
    keep_settings = {s.upper() for s in a.settings.replace(",", " ").split()}
    rename = dict(p.split("=", 1) for p in a.rename.split() if p)
    a.out.mkdir(parents=True, exist_ok=True)
    for run in a.runs:
        recs = []
        for f in sorted(glob.glob(str(a.root / run / "shard_*" / "rows.jsonl"))):
            for line in open(f):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("status") == "ok" and r.get("arm") in keep_arms and \
                        (not keep_settings or str(r.get("setting_id")).upper() in keep_settings):
                    recs.append({c: r.get(c) for c in COLS})
        df = pd.DataFrame(recs, columns=COLS)
        n_dup = int(df.duplicated(KEY, keep="last").sum())
        df = df.drop_duplicates(KEY, keep="last").dropna(axis=1, how="all").sort_values(KEY).reset_index(drop=True)
        p = a.out / f"{rename.get(run, run)}.csv.gz"
        df.to_csv(p, index=False, compression={"method": "gzip", "mtime": 0})
        print(f"{run} -> {p}: {len(df)} rows, arms {sorted(df.arm.unique())}, {n_dup} duplicate rows dropped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
