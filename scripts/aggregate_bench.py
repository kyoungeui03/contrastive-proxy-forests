#!/usr/bin/env python3
"""Collect every shard's rows.jsonl -> results tables (synthetic benchmark).

Reported, following the NC-CSF paper (arXiv 2608.19749, Sec. 4 and App. D.4):
  * mean RMSE / MAE / |bias| / Pearson / subgroup bias per (target, arm), per lane, per family;
  * oracle-gap closure on CELL-AVERAGED RMSE per (target, case, setting):
        closure = 1 - (RMSE_arm - RMSE_oracle) / (RMSE_ref - RMSE_oracle),  ref = nccsf (PCA proxies)
    scenarios where the reference does not trail the oracle (gap <= 0) are excluded and counted;
  * paired per-dataset differences RMSE_arm - RMSE_ref (ref = nccsf and nccsf_oracle) with the
    Monte Carlo SE, a 95% interval and the number of wins (paper App. D.4 format).  These quantify
    Monte Carlo uncertainty in mean test RMSE across replications, NOT uncertainty of a CATE.
No per-dataset bootstrap is run on synthetic data (the paper does not either); real-data runs
report Dirichlet-bootstrap intervals and E-values.

  python scripts/aggregate_bench.py --root results/bench_paper_raw --plan main
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpf.paths import results_root   # noqa: E402

KEY = ["case_id", "setting_id", "rep", "target", "arm"]


def load_rows(root: Path):
    rows, configs = [], []
    for f in sorted(root.rglob("rows.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        cfg = f.parent / "bench_config.json"
        if cfg.exists():
            configs.append(json.loads(cfg.read_text()))
    if not rows:
        raise SystemExit(f"no rows under {root}")
    df = pd.DataFrame(rows)
    df["_key"] = df[KEY].astype(str).agg("|".join, axis=1)
    ok = df[df["status"] == "ok"].drop_duplicates("_key", keep="last")
    bad = df[(df["status"] != "ok") & ~df["_key"].isin(set(ok["_key"]))].drop_duplicates("_key", keep="last")
    return ok, bad, configs


def closure_table(ok: pd.DataFrame, ref="nccsf", oracle="nccsf_oracle", metric="test_rmse"):
    cell = ok.groupby(["target", "case_id", "setting_id", "arm"])[metric].mean().unstack("arm")
    if ref not in cell.columns or oracle not in cell.columns:
        return pd.DataFrame()
    gap = cell[ref] - cell[oracle]
    valid = gap > 1e-9
    out = []
    for arm in cell.columns:
        if arm in (ref, oracle):
            continue
        cl = (1 - (cell[arm] - cell[oracle]) / gap)[valid].dropna()
        s = cl.groupby(level="target").agg(["mean", "median", "count"])
        s["scenarios_gap_le0_excluded"] = (~valid).groupby(level="target").sum()
        s["arm"] = arm
        out.append(s.reset_index())
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def paired_table(ok: pd.DataFrame, refs=("nccsf", "nccsf_oracle"), metric="test_rmse", group=("target",)):
    index = list(group) + [k for k in ("case_id", "setting_id", "rep") if k not in group]   # one row per dataset
    piv = ok.pivot_table(index=index, columns="arm", values=metric)
    out = []
    for ref in refs:
        if ref not in piv.columns:
            continue
        for arm in piv.columns:
            if arm == ref:
                continue
            d = (piv[arm] - piv[ref]).dropna()
            for g, dg in d.groupby(level=list(range(len(group)))):
                v = dg.to_numpy()
                if len(v) == 0:
                    continue
                se = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
                row = dict(zip(group, g if isinstance(g, tuple) else (g,)))
                row.update({"arm": arm, "ref": ref, "n_datasets": int(len(v)), "mean_diff": float(v.mean()), "mc_se": se,
                            "ci_lo": float(v.mean() - 1.96 * se), "ci_hi": float(v.mean() + 1.96 * se),
                            "wins": int(np.sum(v < 0)), "win_frac": float(np.mean(v < 0)),
                            "ref_mean": float(piv.loc[dg.index, ref].mean())})
                row["relative_reduction"] = float(-row["mean_diff"] / row["ref_mean"]) if row["ref_mean"] else float("nan")
                out.append(row)
    return pd.DataFrame(out)


def missing_vs_plan(ok: pd.DataFrame, configs, plan_name):
    if not plan_name:
        return []
    from cpf.arms import ARMS
    from cpf.dgp import experiment_plan
    arms, targets = set(), set()
    for c in configs:
        arms |= {a for a in c.get("arms", []) if a in ARMS}
        targets |= set(c.get("targets", []))
    have = set(ok["_key"])
    miss = []
    for cid, sid, r in experiment_plan(plan_name):
        for a in sorted(arms):
            for t in sorted(targets):
                k = "|".join(map(str, (cid, sid, r, t, a)))
                if k not in have:
                    miss.append(k)
    return miss


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(results_root() / "bench"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--plan", default=None, choices=["full", "pilot"], help="list keys missing relative to this plan")
    args = ap.parse_args()
    root = Path(args.root)
    out = Path(args.out) if args.out else root / "aggregate"
    out.mkdir(parents=True, exist_ok=True)
    ok, bad, configs = load_rows(root)
    ok.drop(columns=["_key"]).to_csv(out / "results_full.csv", index=False)
    if len(bad):
        bad.drop(columns=["_key"]).to_csv(out / "excluded_rows.csv", index=False)
    ok = ok.assign(test_abs_bias=ok["test_bias"].abs())
    metrics = [c for c in ("test_rmse", "test_mae", "test_abs_bias", "test_pearson", "test_sign_acc",
                           "test_subgroup_maxabs_bias_tau", "test_subgroup_maxabs_bias_x0",
                           "train_oof_rmse", "train_insample_rmse", "diag_sigma_min", "diag_u_r2_incr",
                           "diag_v_r2_incr", "diag_p_r2_incr", "diag_base_u_r2_incr", "fit_seconds") if c in ok.columns]
    by_arm = ok.groupby(["target", "arm"])[metrics].mean().round(4)
    by_arm["n_rows"] = ok.groupby(["target", "arm"]).size()
    by_arm.to_csv(out / "summary_by_arm.csv")
    by_lane = ok.groupby(["target", "usage", "arm"])[["test_rmse", "test_mae", "test_abs_bias", "test_pearson"]].mean().round(4)
    by_lane.to_csv(out / "summary_by_lane.csv")
    by_family = ok.groupby(["target", "family", "arm"])[["test_rmse", "test_mae", "test_pearson"]].mean().round(4)
    by_family.to_csv(out / "summary_by_family.csv")
    by_setting = ok.groupby(["target", "setting_id", "arm"])["test_rmse"].mean().unstack("arm").round(4)
    by_setting.to_csv(out / "rmse_by_setting.csv")
    by_case = ok.groupby(["target", "case_id", "arm"])["test_rmse"].mean().unstack("arm").round(4)
    by_case.to_csv(out / "rmse_by_case.csv")
    cl = closure_table(ok)
    if len(cl):
        cl.to_csv(out / "oracle_gap_closure.csv", index=False)
    pairs = paired_table(ok)
    if len(pairs):
        pairs.to_csv(out / "paired_differences.csv", index=False)
    pairs_setting = paired_table(ok, group=("target", "setting_id"))
    if len(pairs_setting):
        pairs_setting.to_csv(out / "paired_differences_by_setting.csv", index=False)
    missing = missing_vs_plan(ok, configs, args.plan)
    if args.plan:
        pd.Series(missing, name="missing_key", dtype=str).to_csv(out / "missing_keys.csv", index=False)
    n_ds = ok[["case_id", "setting_id", "rep"]].drop_duplicates().shape[0]
    lines = ["# CPF benchmark summary", "",
             f"rows ok={len(ok)}  excluded(error/partial)={len(bad)}  datasets={n_ds}"
             + (f"  missing_keys_vs_{args.plan}={len(missing)}" if args.plan else ""), "",
             "test_* = 20,000 held-out rows (production serving); train_oof_* = training rows served out-of-fold.", "",
             "## mean metrics by arm", "", by_arm.to_markdown(), ""]
    if len(cl):
        lines += ["## oracle-gap closure on scenario-averaged RMSE (1 = oracle, 0 = NC-CSF with PCA proxies)", "",
                  cl.round(3).to_markdown(index=False), ""]
    if len(pairs):
        lines += ["## paired per-dataset RMSE differences (arm - ref; negative = arm better; MC SE across datasets)", "",
                  pairs.round(4).to_markdown(index=False), ""]
    (out / "SUMMARY.md").write_text("\n".join(lines))
    print("\n".join(lines[:12]))
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
