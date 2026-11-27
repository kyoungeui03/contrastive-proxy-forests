#!/usr/bin/env python3
"""Ablation ladder and group means of a CPF run (arms preset 'paper').

  python scripts/report_ablation.py --root results/bench_paper_raw --input-free-from results/bench_paper
  python scripts/report_ablation.py --root paper/runs/bench_paper_raw.csv.gz \
      --input-free-from paper/runs/bench_paper.csv.gz          # the published per-dataset metrics
  python scripts/report_ablation.py --root paper/runs/bench_paper.csv.gz    # the embed run (rows 'w/o dictionary')

Group means (the paper's main, ablation and baseline tables) pool every finished dataset of a group, all cases.

Rungs (one change each, all on the NC-CSF engine family):
  L1 nccsf        PCA proxies: keep the high-VARIANCE directions of each modality
  L2 cpf_cca_nox  keep the directions the two modalities SHARE (plain CCA)         L1 -> L2 = the contrastive principle
  L3 cpf_cca      keep what they share BEYOND X (our model)                       L2 -> L3 = X-conditioning
  side csf_cca    our proxies used as covariates (no bridge)                       csf_cca vs L3 = the bridge / engine
  top  nccsf_oracle  the true U                                                    L3 vs top = what is left
Paired per-dataset differences (negative = the second arm is better), Monte Carlo SE across datasets,
win rate, and the share of the PCA-to-oracle gap our model closes.  Accuracy metrics on the 20,000 held-out
rows of every dataset: RMSE (primary), MAE, and the bias of the average effect, mean(tau_hat - tau), shown
both signed and as |bias| averaged over datasets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

STEPS = [("L1->L2 shared vs variance", "nccsf", "cpf_cca_nox"),
         ("L2->L3 + X-conditioning", "cpf_cca_nox", "cpf_cca"),
         ("L1->L3 our model vs PCA", "nccsf", "cpf_cca"),
         ("bridge: covariate -> NC-CSF", "csf_cca", "cpf_cca"),
         ("left: ours -> oracle", "cpf_cca", "nccsf_oracle")]
ORDER = ["nccsf", "cpf_cca_nox", "cpf_cca", "csf_cca", "nccsf_oracle"]
# every other arm of the paper set, compared with cpf_cca pair by pair
OTHERS = ["csf_x", "cpf_infonce", "grf_x", "grf_cov", "rsf_t_cov", "rsf_s_cov"]
INPUT_FREE = ("nccsf_oracle", "csf_x", "grf_x")        # X only / true U: identical under embed and raw inputs
GROUP_A = ("S8", "HT3S", "HBIS", "HALL")
GROUP_B = ("D", "HV", "HLOW", "RARE", "EMOD", "MULTI", "MISS")


def load(root: Path) -> pd.DataFrame:
    if root.suffix == ".gz" or root.suffix == ".csv":      # published per-dataset metrics (scripts/export_runs.py)
        df = pd.read_csv(root)
        return df[df.status == "ok"].drop_duplicates(["case_id", "setting_id", "rep", "target", "arm"], keep="last")
    rows = []
    files = sorted(root.glob("shard_*/rows.jsonl")) or sorted(root.glob("rows.jsonl")) or sorted(root.glob("*/rows.jsonl"))
    for f in files:                   # benchmark shards
        for line in f.read_text(errors="replace").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status") == "ok":
                rows.append(r)
    if not rows:
        raise SystemExit(f"no ok rows under {root}")
    return pd.DataFrame(rows).drop_duplicates(["case_id", "setting_id", "rep", "target", "arm"], keep="last")


def step_cell(sub: pd.DataFrame, a: str, b: str) -> str:
    if a not in sub or b not in sub:
        return "-"
    d = (sub[b] - sub[a]).dropna().to_numpy()            # b - a: negative = b better
    if len(d) == 0:
        return "-"
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    star = "*" if np.isfinite(se) and abs(d.mean()) > 1.96 * se else " "
    return f"{d.mean():+.4f}±{se:.4f}{star} {np.mean(d < 0):4.0%}"


def group_means(df: pd.DataFrame) -> None:
    """The paper's group means: every finished dataset of the group (all cases), per arm; Delta vs cpf_cca in %."""
    arms = [a for a in ORDER + OTHERS if a in set(df["arm"])]
    for tg in ("RMST", "survival.probability"):
        for g, settings in (("A (strong style)", GROUP_A), ("B (no style)", GROUP_B)):
            s = df[(df["target"] == tg) & df["setting_id"].isin(settings)]
            if s.empty:
                continue
            m = s.assign(abs_bias=s["test_bias"].abs()).groupby("arm")[["test_rmse", "test_mae", "abs_bias"]].mean()
            m = m.reindex([a for a in arms if a in m.index])
            m["n"] = s.groupby("arm").size()
            if "cpf_cca" in m.index:
                m["dRMSE_vs_cpf_%"] = 100 * (m["test_rmse"] / m.loc["cpf_cca", "test_rmse"] - 1)
            print(f"\n=== group means, {tg}, group {g} ===")
            print(m.round(4).to_string())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/bench_paper_raw")
    ap.add_argument("--input-free-from", default=None,
                    help="run whose X-only and true-U rows complete --root (the raw-input main run reused them from "
                         "the embed run: results/bench_paper or paper/runs/bench_paper.csv.gz)")
    a = ap.parse_args()
    df = load(Path(a.root))
    if a.input_free_from:
        extra = load(Path(a.input_free_from))
        df = pd.concat([extra[extra["arm"].isin(INPUT_FREE)], df]).drop_duplicates(
            ["case_id", "setting_id", "rep", "target", "arm"], keep="last")
    group_means(df)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    p = df.pivot_table(index=["target", "setting_id", "case_id", "rep"], columns="arm", values="test_rmse")
    arms = [x for x in ORDER if x in p.columns]
    p = p[arms].dropna()
    n_ds = p.reset_index()[["setting_id", "case_id", "rep"]].drop_duplicates().shape[0]
    print(f"{a.root}: {n_ds} complete datasets, arms {arms}")
    for tg in ("RMST", "survival.probability"):
        if tg not in p.index.get_level_values(0):
            continue
        q = p.loc[tg]
        print(f"\n=== {tg} ===")
        print("mean test RMSE by setting (lower is better):")
        print(q.groupby(level="setting_id").mean().round(4).assign(n=q.groupby(level="setting_id").size()).to_string())
        for metric, label in (("test_mae", "MAE"), ("test_bias", "signed bias mean(tau_hat - tau)")):
            if metric in df.columns:
                m_ = df[df["target"] == tg].pivot_table(index=["setting_id", "case_id", "rep"], columns="arm", values=metric)
                m_ = m_[[x for x in arms if x in m_.columns]]
                print(f"\nmean {label} by setting:")
                print(m_.groupby(level="setting_id").mean().round(4).to_string())
                if metric == "test_bias":
                    print("\nmean |bias| by setting:")
                    print(m_.abs().groupby(level="setting_id").mean().round(4).to_string())
        print("\nladder steps (second - first; negative = the step helps), mean±MC-SE (*: |mean| > 1.96 SE), win%:")
        rows = []
        for name, sub in [("ALL", q)] + [(s, q.xs(s, level="setting_id")) for s in sorted(q.index.get_level_values("setting_id").unique())]:
            rows.append([name] + [step_cell(sub, x, y) for _, x, y in STEPS])
        print(pd.DataFrame(rows, columns=["setting"] + [s for s, _, _ in STEPS]).to_string(index=False))
        others = [a for a in OTHERS if a in df["arm"].unique()]
        if others:
            full = df[df["target"] == tg].pivot_table(index=["setting_id", "case_id", "rep"], columns="arm", values="test_rmse")
            cols = [a for a in ORDER + others if a in full.columns]
            print("\nmean test RMSE by setting, ALL arms (each arm over its own datasets; n = datasets with every arm):")
            print(full[cols].groupby(level="setting_id").mean().round(4)
                  .assign(n=full[cols].dropna().groupby(level="setting_id").size()).to_string())
            print("\ncpf_cca vs every other arm (other - cpf_cca; POSITIVE = cpf_cca better), mean±MC-SE (*), cpf_cca win%:")
            rows2 = []
            for name, sub_ in [("ALL", full)] + [(s_, full.xs(s_, level="setting_id")) for s_ in sorted(full.index.get_level_values("setting_id").unique())]:
                cells = []
                for a in [x for x in ["nccsf", "cpf_cca_nox", "csf_cca"] + others if x in full.columns]:
                    d = (sub_[a] - sub_["cpf_cca"]).dropna().to_numpy() if "cpf_cca" in sub_ else np.array([])
                    if len(d) < 2:
                        cells.append("-")
                        continue
                    se = d.std(ddof=1) / np.sqrt(len(d))
                    cells.append(f"{d.mean():+.4f}{'*' if abs(d.mean()) > 1.96 * se else ' '} {np.mean(d > 0):4.0%}")
                rows2.append([name] + cells)
            hdr = ["setting"] + [x for x in ["nccsf", "cpf_cca_nox", "csf_cca"] + others if x in full.columns]
            print(pd.DataFrame(rows2, columns=hdr).to_string(index=False))
        if {"nccsf", "cpf_cca", "nccsf_oracle"} <= set(q.columns):
            cell = q.groupby(level=["setting_id", "case_id"]).mean()
            gap = cell["nccsf"] - cell["nccsf_oracle"]
            ok = gap > 1e-9
            closed = ((cell["nccsf"] - cell["cpf_cca"]) / gap)[ok]
            print(f"\nshare of the PCA-to-oracle gap closed by cpf_cca (scenario-averaged; {int((~ok).sum())} scenarios "
                  f"where PCA already matches the oracle excluded): median {closed.median():+.0%}, "
                  f"by setting: " + "  ".join(f"{s} {v:+.0%}" for s, v in closed.groupby(level='setting_id').median().items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
