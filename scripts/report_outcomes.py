#!/usr/bin/env python3
"""Continuous and binary outcomes -> the paper's table and a summary.

    python scripts/report_outcomes.py                                     # from results/general_main
    python scripts/report_outcomes.py --root paper/runs/general_main.csv.gz   # the published per-dataset metrics

Writes paper/tables/tab_general_body.tex (both outcomes x groups A, B: NC-CF with true U / CPF / PCA proxies / X only,
causal forest with covariates / X only; RMSE, MAE, |Bias|, Delta CPF vs PCA) and paper/summaries/outcomes.md.
Statistics as the paper: per-dataset metrics on the 20,000 test rows; group means over datasets; paired differences over
the datasets where both arms finished; z = mean difference / its standard error; a dagger marks |z| < 2.
Groups use the 6 strong-confounding cases; the weak cases (2, 10) are reported separately.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cpf.dgp.grid import GENERAL_GROUP_A, GENERAL_SETTINGS, MAIN_STRONG_CASES, MAIN_WEAK_CASES  # noqa: E402

TAB, SUM = ROOT / "paper" / "tables", ROOT / "paper" / "summaries"
OUTCOMES = ("continuous", "binary")
KEY = ["case", "setting", "rep", "outcome"]
PEND = r"\textcolor{red}{--}"
ROWS = [("NC-CF", [("ncf_oracle", "true $U$"), ("ncf_cca", "CPF proxies"), ("ncf_pca", "PCA proxies"), ("ncf_x", "no proxies ($X$ only)")]),
        ("Causal forest", [("cf_cov", "$X$ + PCA proxies as covariates"), ("cf_x", "$X$ only")])]
PAIRS = (("ncf_cca", "ncf_pca"),)
SUMMARY: list[str] = []


def say(s=""):
    SUMMARY.append(s)
    print(s)


def load(root: Path) -> pd.DataFrame:
    """Finished rows of the non-survival runs: shard_*/rows.jsonl under root (searched recursively), or a published
    per-dataset file <run>.csv.gz (scripts/export_runs.py)."""
    if root.suffix in (".gz", ".csv"):
        files, rows = [root], pd.read_csv(root).to_dict("records")
    else:
        files = sorted(glob.glob(str(root / "**" / "rows.jsonl"), recursive=True))
        rows = []
        for f in files:
            for line in open(f):
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    recs = []
    for r in rows:
        if r.get("status") != "ok" or r.get("round") != "general":
            continue
        recs.append({"case": r["case_id"], "setting": r["setting_id"], "rep": r["rep"], "outcome": r["outcome"],
                     "arm": r["arm"], "rmse": r["test_rmse"], "mae": r["test_mae"], "bias": r["test_bias"],
                     "absbias": abs(r["test_bias"]), "u_r2_lin": r.get("diag_u_r2_lin_incr", np.nan)})
    df = pd.DataFrame(recs)
    if len(df):
        df = df.drop_duplicates(["case", "setting", "rep", "outcome", "arm"], keep="last")
    say(f"rows: {len(df)} from {len(files)} files under {root}")
    return df


def complete(df, arms):
    """Rows of (dataset, outcome) pairs where every arm in `arms` finished; says how many pairs were dropped."""
    if df.empty:
        return df
    d = df[df.arm.isin(arms)]
    n = d.groupby(KEY).arm.nunique()
    keep = n[n == len(arms)].index
    say(f"complete (dataset, outcome) pairs: {len(keep)} of {len(n)} (dropped {len(n) - len(keep)} with an unfinished arm)")
    return d.set_index(KEY).loc[keep].reset_index()


def paired(df, arm, ref, metric="rmse"):
    """(mean arm, mean ref, relative change of means %, z of the paired difference arm - ref, n)."""
    a = df[df.arm == arm].set_index(KEY)[metric]
    b = df[df.arm == ref].set_index(KEY)[metric]
    j = a.index.intersection(b.index)
    if len(j) < 3:
        return (np.nan,) * 4 + (len(j),)
    d = (a[j] - b[j]).to_numpy()
    se = d.std(ddof=1) / math.sqrt(len(d))
    return a[j].mean(), b[j].mean(), 100 * (a[j].mean() / b[j].mean() - 1), d.mean() / se if se > 0 else np.nan, len(j)


def fmt(v, nd=4):
    if v is None or not np.isfinite(v):
        return PEND
    s = f"{v:.{nd}f}"
    return s[1:] if s.startswith("0.") else ("-" + s[2:] if s.startswith("-0.") else s)


def sf(v, nd=4):
    """Plain-text number for the summary ('--' when missing)."""
    return "--" if v is None or not np.isfinite(v) else fmt(v, nd)


def pct(rel, z):
    if rel is None or not np.isfinite(rel):
        return PEND
    return f"${rel:+.1f}$" + (r"$^\dagger$" if np.isfinite(z) and abs(z) < 2 else "")


def group(df, grp):
    strong = df[df.case.isin(MAIN_STRONG_CASES)]
    return strong[strong.setting.isin(GENERAL_GROUP_A)] if grp == "A" else strong[~strong.setting.isin(GENERAL_GROUP_A)]


def table(df):
    lines = [r"\begin{tabular}{@{}ll rrr rrr rrr rrr@{}}", r"\toprule",
             r"&& \multicolumn{6}{c}{Continuous outcome} & \multicolumn{6}{c}{Binary outcome}\\",
             r"\cmidrule(lr){3-8}\cmidrule(l){9-14}",
             r"&& \multicolumn{3}{c}{Group A} & \multicolumn{3}{c}{Group B} & \multicolumn{3}{c}{Group A} & \multicolumn{3}{c}{Group B}\\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(l){12-14}",
             r"Estimator & Proxies & RMSE & MAE & \Bias & RMSE & MAE & \Bias & RMSE & MAE & \Bias & RMSE & MAE & \Bias\\",
             r"\midrule"]
    for est, arms in ROWS:
        for i, (arm, label) in enumerate(arms):
            cells = []
            for oc in OUTCOMES:
                for grp in ("A", "B"):
                    sub = group(df[df.outcome == oc], grp) if len(df) else df
                    for m in ("rmse", "mae", "absbias"):
                        v = sub[sub.arm == arm][m].mean() if len(sub) else np.nan
                        cells.append((r"\textbf{" + fmt(v) + "}") if arm.endswith("_cca") and np.isfinite(v) else fmt(v))
            lines.append(f"{est if i == 0 else ''} & {label} & " + " & ".join(cells) + r"\\")
        if est != ROWS[-1][0]:
            lines.append(r"\midrule")
    for arm, ref in PAIRS:
        cells = []
        for oc in OUTCOMES:
            for grp in ("A", "B"):
                sub = group(df[df.outcome == oc], grp) if len(df) else df
                for m in ("rmse", "mae", "absbias"):
                    _, _, rel, z, _ = paired(sub, arm, ref, m) if len(sub) else (np.nan,) * 5
                    cells.append(pct(rel, z))
        name = "NC-CF"
        lines.append(r"\midrule" if arm == "ncf_cca" else "")
        lines.append(rf"\multicolumn{{2}}{{@{{}}l}}{{$\Delta$ CPF vs PCA, {name} (\%)}} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(l for l in lines if l) + "\n"


def write(name, body):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / name).write_text(body)


def gap(sub, arm):
    x, o, e = (sub[sub.arm == a].rmse.mean() for a in ("ncf_x", "ncf_oracle", arm))
    return 100 * (x - e) / (x - o) if np.isfinite(x - o) and (x - o) > 0 else np.nan


def details(df):
    if df.empty:
        return
    say("\n## Per setting: CPF vs PCA proxies, paired RMSE (strong cases)")
    for oc in OUTCOMES:
        for arm, ref in PAIRS:
            parts = []
            for sid in GENERAL_SETTINGS:
                sub = df[(df.outcome == oc) & (df.setting == sid) & df.case.isin(MAIN_STRONG_CASES)]
                _, _, rel, z, n = paired(sub, arm, ref)
                parts.append(f"{sid} {rel:+.0f}% (z {z:+.1f})" if np.isfinite(rel) else f"{sid} --")
            say(f"  {oc:10s} {arm.split('_')[0]:5s}: " + "; ".join(parts))
    say("\n## Oracle-gap closure, NC-CF (ncf_x -> ncf_oracle), group means")
    for oc in OUTCOMES:
        for grp in ("A", "B"):
            sub = group(df[df.outcome == oc], grp)
            say(f"  {oc:10s} group {grp}: CPF {gap(sub, 'ncf_cca'):.1f}%  PCA {gap(sub, 'ncf_pca'):.1f}%")
    say("\n## Weak-confounding check (cases 2, 10 x D, S8): CPF vs PCA, paired RMSE")
    for oc in OUTCOMES:
        sub = df[(df.outcome == oc) & df.case.isin(MAIN_WEAK_CASES)]
        for arm, ref in PAIRS:
            a, b, rel, z, n = paired(sub, arm, ref)
            say(f"  {oc:10s} {arm:9s}: {sf(a)} vs {sf(b)} ({rel:+.1f}%, z {z:+.1f}, n {n})" if n >= 3 else f"  {oc} {arm}: --")
    say("\n## Linear R^2 of U carried by the proxies (test rows), group means")
    for grp in ("A", "B"):
        sub = group(df[df.outcome == "continuous"], grp)
        say(f"  group {grp}: CPF {sub[sub.arm == 'ncf_cca'].u_r2_lin.mean():.3f}  PCA {sub[sub.arm == 'ncf_pca'].u_r2_lin.mean():.3f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT / "results" / "general_main"),
                    help="folder holding shard_*/rows.jsonl (searched recursively), or a published <run>.csv.gz")
    ap.add_argument("--no-write", action="store_true", help="print only; do not write paper/")
    args = ap.parse_args()
    df = load(Path(args.root).expanduser())
    if len(df):
        n_ds = df.groupby(["case", "setting", "rep"]).ngroups
        say(f"datasets with at least one finished row: {n_ds}/640")
        say(df.groupby(["outcome", "arm"]).size().unstack(0).to_string())
    df = complete(df, [arm for _, arms in ROWS for arm, _ in arms])
    body = table(df)
    details(df)
    if not args.no_write:
        write("tab_general_body.tex", body)
        SUM.mkdir(parents=True, exist_ok=True)
        (SUM / "outcomes.md").write_text("\n".join(SUMMARY) + "\n")
        say(f"\nwrote {TAB}/tab_general_body.tex and {SUM}/outcomes.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
