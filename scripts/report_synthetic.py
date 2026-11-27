#!/usr/bin/env python3
"""Synthetic sweeps and representation baselines -> the paper's tables, figures and a plain-text summary.

    python scripts/report_synthetic.py                 # from results/ (rows.jsonl of the runs)
    python scripts/report_synthetic.py --root paper    # from the published per-dataset metrics in paper/runs/

Writes into paper/ (tables/ holds the bodies the paper \\inputs; captions live in the paper):
  figures/fig_phase.pdf / .png      style multiplier 0 -> 16: CATE RMSE (both targets), oracle-gap closure, linear R^2 of U
  figures/fig_pool.pdf, fig_dsweep.pdf    pool-size and proxy-dimension sweeps
  tables/tab_reps_body.tex          CPF vs other representation learners / full-feature adjustment (RMST; groups A, B)
  tables/tab_reps_sp_body.tex       the same for the survival probability
  tables/tab_pool_body.tex, tab_dsweep_body.tex, tab_phase_body.tex   appendix numbers of the sweeps
  summaries/synthetic.md            every number the text quotes, with paired z statistics
Statistics: per-dataset metrics (RMSE, MAE, |Bias| = |mean bias|), averaged over datasets; paired differences against CPF
over the datasets where both arms finished; z = mean difference / its standard error.  A dagger marks |z| < 2.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper"
TAB, FIG, SUM = OUT / "tables", OUT / "figures", OUT / "summaries"
GROUP_A = ("S8", "HT3S", "HBIS", "HALL")
TARGETS = ("RMST", "survival.probability")
METRICS = ("rmse", "mae", "absbias")
STYLE = {"ST0": 0.0, "ST025": 0.25, "ST05": 0.5, "ST1": 1.0, "ST2": 2.0, "ST4": 4.0, "ST8": 8.0, "ST16": 16.0}
POOL = {"P500": 500, "P1000": 1000, "P2500": 2500, "P5000": 5000, "P10000": 10000}
DS = (2, 4, 8, 16, 32)
LABEL = {"cpf_cca": "CPF (ours)", "nccsf": "NC-CSF (PCA)", "nccsf_pls": "PLS", "nccsf_dcca": "Deep CCA",
         "nccsf_embed": "Embedding, uncompressed", "grf_full": "GRF, all features", "nccsf_oracle": "NC-CSF oracle",
         "csf_x": "CSF-X", "grf_cov": "GRF-cov"}
COLOR = {"grf_cov": "#1f77b4", "nccsf": "#ff7f0e", "cpf_cca": "#d62728", "nccsf_oracle": "#2ca02c", "csf_x": "#7f7f7f"}
MARK = {"grf_cov": "s", "nccsf": "o", "cpf_cca": "D", "nccsf_oracle": "^", "csf_x": "x"}
PEND = r"\textcolor{red}{--}"
SUMMARY: list[str] = []


def say(s=""):
    SUMMARY.append(s)
    print(s)


# ---------------------------------------------------------------------------------------------------------------------
def outdirs():
    for p in (TAB, FIG, SUM):
        p.mkdir(parents=True, exist_ok=True)


def iter_records(root: Path, run: str):
    """The finished ('ok') rows of one run: <root>/<run>/shard_*/rows.jsonl as the runners write them, or else the
    published per-dataset metrics <root>/runs/<run>.csv.gz (scripts/export_runs.py)."""
    files = sorted(glob.glob(str(root / run / "shard_*" / "rows.jsonl")))
    if files:
        for f in files:
            for line in open(f):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("status") == "ok":
                    yield r
        return
    pub = root / "runs" / f"{run}.csv.gz"
    if pub.exists():
        d = pd.read_csv(pub)
        yield from d[d.status == "ok"].to_dict("records")


def load_rows(root: Path, tag: str) -> pd.DataFrame:
    recs = []
    for r in iter_records(root, f"bench_{tag}"):
        recs.append({"case": r["case_id"], "setting": r["setting_id"], "rep": r["rep"], "target": r["target"],
                     "arm": r["arm"], "rmse": r["test_rmse"], "mae": r["test_mae"], "absbias": abs(r["test_bias"]),
                     "u_r2_lin": r.get("diag_u_r2_lin_incr", np.nan), "n_pretrain": r.get("n_pretrain"),
                     "d": r.get("d_rep")})
    df = pd.DataFrame(recs)
    if len(df):
        df = df.drop_duplicates(["case", "setting", "rep", "target", "arm"], keep="last")
    return df


def complete(df: pd.DataFrame, arms) -> pd.DataFrame:
    """Rows of datasets (case, setting, rep, target) where every arm in `arms` finished."""
    if df.empty:
        return df
    d = df[df.arm.isin(arms)]
    n = d.groupby(["case", "setting", "rep", "target"]).arm.nunique()
    keep = n[n == len(arms)].index
    return d.set_index(["case", "setting", "rep", "target"]).loc[keep].reset_index()


def paired(df: pd.DataFrame, arm: str, ref: str, metric: str):
    """(mean arm, mean ref, relative change of means %, z of the paired difference, n datasets)."""
    a = df[df.arm == arm].set_index(["case", "setting", "rep", "target"])[metric]
    b = df[df.arm == ref].set_index(["case", "setting", "rep", "target"])[metric]
    j = a.index.intersection(b.index)
    if len(j) < 3:
        return (np.nan,) * 4 + (len(j),)
    diff = (a[j] - b[j]).to_numpy()
    se = diff.std(ddof=1) / math.sqrt(len(diff))
    return a[j].mean(), b[j].mean(), 100 * (a[j].mean() / b[j].mean() - 1), diff.mean() / se if se > 0 else np.nan, len(j)


def fmt(v, nd=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return PEND
    s = f"{v:.{nd}f}"
    return s[1:] if s.startswith("0.") else ("-" + s[2:] if s.startswith("-0.") else s)


def pct(v, z=None):
    if v is None or not np.isfinite(v):
        return PEND
    return f"${v:+.1f}$" + (r"\ns" if (z is not None and np.isfinite(z) and abs(z) < 2) else "")


def write(name: str, body: str):
    outdirs()
    (TAB / name).write_text(body)


# ---------------------------------------------------------------------------------------------------------------------
def reps_tables(root):
    """One row per representation / adjustment strategy, groups A and B, paired against CPF."""
    arms = ["cpf_cca", "nccsf", "nccsf_pls", "nccsf_dcca", "nccsf_embed", "grf_full"]
    df = complete(load_rows(root, "baselines_raw"), arms)
    say("## Other representation learners and full-feature adjustment (plan paper11)")
    n_ds = df.groupby(["case", "setting", "rep"]).ngroups if len(df) else 0
    say(f"complete datasets: {n_ds}/700")
    for tgt, fname in (("RMST", "tab_reps_body.tex"), ("survival.probability", "tab_reps_sp_body.tex")):
        lines = [r"\begin{tabular}{@{}l rrrr rrrr@{}}", r"\toprule",
                 r"& \multicolumn{4}{c}{Group A (style)} & \multicolumn{4}{c}{Group B}\\",
                 r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
                 r"Proxies & RMSE & MAE & \Bias & $\Delta$RMSE & RMSE & MAE & \Bias & $\Delta$RMSE\\", r"\midrule"]
        for arm in arms:
            cells = []
            for grp in ("A", "B"):
                sub = df[(df.target == tgt) & (df.setting.isin(GROUP_A) == (grp == "A"))] if len(df) else df
                for m in METRICS:
                    v = sub[sub.arm == arm][m].mean() if len(sub) else np.nan
                    cells.append((r"\textbf{" + fmt(v) + "}") if arm == "cpf_cca" and np.isfinite(v) else fmt(v))
                if arm == "cpf_cca":
                    cells.append("--")
                else:
                    a, b, rel, z, n = paired(sub, arm, "cpf_cca", "rmse") if len(sub) else (np.nan,) * 5
                    cells.append(pct(rel, z))
                    say(f"  {tgt:20s} group {grp}  {arm:12s} RMSE {fmt(a)} vs CPF {fmt(b)}  ({rel:+.1f}% vs CPF, z={z:.1f}, n={n})"
                        if np.isfinite(rel) else f"  {tgt} group {grp} {arm}: pending")
            lines.append(f"{LABEL[arm]} & " + " & ".join(cells) + r"\\")
            if arm == "cpf_cca":
                lines.append(r"\midrule")
        lines += [r"\bottomrule", r"\end{tabular}"]
        write(fname, "\n".join(lines) + "\n")


# ---------------------------------------------------------------------------------------------------------------------
def gap(sub, arm):
    """Share of the CSF-X -> oracle error gap closed by `arm`, from group means (as Table 3 of the paper)."""
    x, o, e = (sub[sub.arm == a].rmse.mean() for a in ("csf_x", "nccsf_oracle", arm))
    return 100 * (x - e) / (x - o) if np.isfinite(x - o) and (x - o) > 0 else np.nan


def phase(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = ["nccsf_oracle", "nccsf", "cpf_cca", "csf_x", "grf_cov"]
    df = complete(load_rows(root, "style_sweep_raw"), arms)
    say("\n## B1: style sweep (phase transition)")
    rows = []
    for s, r in STYLE.items():
        for tgt in TARGETS:
            sub = df[(df.setting == s) & (df.target == tgt)] if len(df) else df
            if sub.empty:
                continue
            row = {"style": r, "target": tgt, "n": sub.groupby(["case", "rep"]).ngroups}
            for a in arms:
                v = sub[sub.arm == a]
                row[a], row[a + "_se"] = v.rmse.mean(), v.rmse.std(ddof=1) / math.sqrt(max(len(v), 1))
                row[a + "_ur2"] = v.u_r2_lin.mean()
            _, _, rel, z, _ = paired(sub, "cpf_cca", "nccsf", "rmse")
            row.update(rel=rel, z=z, gap_cpf=gap(sub, "cpf_cca"), gap_pca=gap(sub, "nccsf"))
            rows.append(row)
            say(f"  style x{r:<5g} {tgt:20s} CPF {fmt(row['cpf_cca'])}  NC-CSF {fmt(row['nccsf'])}  ({rel:+.1f}%, z={z:.1f})"
                f"  gap closed CPF {row['gap_cpf']:.0f}% / PCA {row['gap_pca']:.0f}%  R2(U) CCA {row['cpf_cca_ur2']:.2f} / PCA "
                f"{row['nccsf_ur2']:.2f}  n={row['n']}")
    t = pd.DataFrame(rows)
    lines = [r"\begin{tabular}{@{}r rrr rr rr@{}}", r"\toprule",
             r"& \multicolumn{3}{c}{RMST CATE RMSE} & \multicolumn{2}{c}{oracle gap closed (\%)} & \multicolumn{2}{c}{linear $R^2$ of $U$}\\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
             r"style & CPF & NC-CSF & $\Delta$ (\%) & CPF & NC-CSF & CPF & NC-CSF\\", r"\midrule"]
    for s, r in STYLE.items():
        q = t[(t["style"] == r) & (t["target"] == "RMST")] if len(t) else t
        if q.empty:
            lines.append(f"$\\times{r:g}$ & " + " & ".join([PEND] * 7) + r"\\")
            continue
        q = q.iloc[0]
        lines.append(f"$\\times{r:g}$ & {fmt(q.cpf_cca)} & {fmt(q.nccsf)} & {pct(q.rel, q.z)} & {q.gap_cpf:.0f} & {q.gap_pca:.0f} & "
                     f"{q.cpf_cca_ur2:.2f} & {q.nccsf_ur2:.2f}" + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_phase_body.tex", "\n".join(lines) + "\n")
    if t.empty:
        say("  (no style-sweep results yet: figure skipped)")
        return
    xs = list(STYLE.values())
    pos = {v: i for i, v in enumerate(xs)}
    plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(1, 4, figsize=(13.5, 3.5))
    for k, tgt in enumerate(TARGETS):
        a = ax[k]
        q = t[t["target"] == tgt]
        for arm in ("csf_x", "grf_cov", "nccsf", "cpf_cca", "nccsf_oracle"):
            x = [pos[v] for v in q["style"]]
            a.errorbar(x, q[arm], yerr=1.96 * q[arm + "_se"], color=COLOR[arm], marker=MARK[arm], lw=2.2 if arm == "cpf_cca" else 1.4,
                       ms=5, capsize=2, label=LABEL[arm])
        sig = q[np.abs(q["z"]) >= 2]
        a.scatter([pos[v] for v in sig["style"]], sig["cpf_cca"], s=110, facecolors="none", edgecolors="#d62728", lw=1.2, zorder=5)
        a.set_title(("(a) RMST" if tgt == "RMST" else "(b) Survival prob.") + ": CATE RMSE", fontsize=12.5)
    q = t[t["target"] == "RMST"]
    ax[2].plot([pos[v] for v in q["style"]], q["gap_pca"], color=COLOR["nccsf"], marker="o", label=LABEL["nccsf"])
    ax[2].plot([pos[v] for v in q["style"]], q["gap_cpf"], color=COLOR["cpf_cca"], marker="D", lw=2.2, label=LABEL["cpf_cca"])
    ax[2].set_title("(c) Oracle gap closed (%)", fontsize=12.5)
    ax[3].plot([pos[v] for v in q["style"]], q["nccsf_ur2"], color=COLOR["nccsf"], marker="o", label="PCA proxies")
    ax[3].plot([pos[v] for v in q["style"]], q["cpf_cca_ur2"], color=COLOR["cpf_cca"], marker="D", lw=2.2, label="CPF proxies")
    ax[3].set_title(r"(d) Linear $R^2$ of $U$ from proxies", fontsize=12.5)
    for a in ax:
        a.set_xticks(range(len(xs)))
        a.set_xticklabels([f"{v:g}" for v in xs], fontsize=10.5)
        a.tick_params(axis="y", labelsize=10.5)
        a.set_xlabel("style / shared signal", fontsize=11.5)
        a.grid(True, color="#e6e6e6")
        a.set_axisbelow(True)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, fontsize=12, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    outdirs()
    fig.savefig(FIG / "fig_phase.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_phase.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
def sweeps(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # pool size
    arms = ["nccsf_oracle", "nccsf", "cpf_cca", "csf_x"]
    df = complete(load_rows(root, "pool_sweep_raw"), arms)
    say("\n## Pool-size sweep (S8 design)")
    lines = [r"\begin{tabular}{@{}r rrr rrr@{}}", r"\toprule",
             r"& \multicolumn{3}{c}{RMST CATE RMSE} & \multicolumn{3}{c}{Survival probability CATE RMSE}\\",
             r"\cmidrule(lr){2-4}\cmidrule(l){5-7}", r"pool & CPF & NC-CSF & $\Delta$ (\%) & CPF & NC-CSF & $\Delta$ (\%)\\",
             r"\midrule"]
    pts = {t: [] for t in TARGETS}
    for s, m in POOL.items():
        cells = []
        for tgt in TARGETS:
            sub = df[(df.setting == s) & (df.target == tgt)] if len(df) else df
            a, b, rel, z, n = paired(sub, "cpf_cca", "nccsf", "rmse") if len(sub) else (np.nan,) * 5
            cells += [fmt(a), fmt(b), pct(rel, z)]
            if np.isfinite(rel):
                pts[tgt].append((m, sub, a, b))
                say(f"  pool {m:>6,} {tgt:20s} CPF {fmt(a)} NC-CSF {fmt(b)} ({rel:+.1f}%, z={z:.1f}, n={n})")
        lines.append(f"{m:,} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_pool_body.tex", "\n".join(lines) + "\n")
    if any(pts.values()):
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        for k, tgt in enumerate(TARGETS):
            for arm in arms:
                xs = [m for m, _, _, _ in pts[tgt]]
                ys = [sub[sub.arm == arm].rmse.mean() for _, sub, _, _ in pts[tgt]]
                ax[k].plot(xs, ys, color=COLOR[arm], marker=MARK[arm], lw=2.2 if arm == "cpf_cca" else 1.4, label=LABEL[arm])
            ax[k].set_xscale("log")
            ax[k].set_xticks(list(POOL.values()))
            ax[k].set_xticklabels([f"{v:,}" for v in POOL.values()])
            ax[k].minorticks_off()
            ax[k].set_xlabel("unlabeled pool size", fontsize=9)
            ax[k].set_title(("RMST" if tgt == "RMST" else "Survival probability") + ": CATE RMSE", fontsize=10)
            ax[k].grid(True, color="#e6e6e6")
        h, lab = ax[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.08))
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(FIG / "fig_pool.pdf", bbox_inches="tight")
        fig.savefig(FIG / "fig_pool.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    # proxy dimension d
    say("\n## d sweep (S8 and D)")
    res = {}
    for d in DS:
        dd = complete(load_rows(root, f"dsweep_d{d}_raw"), ["nccsf", "cpf_cca"])
        for s in ("S8", "D"):
            for tgt in TARGETS:
                sub = dd[(dd.setting == s) & (dd.target == tgt)] if len(dd) else dd
                res[(d, s, tgt)] = paired(sub, "cpf_cca", "nccsf", "rmse") if len(sub) else (np.nan,) * 5
                a, b, rel, z, n = res[(d, s, tgt)]
                if np.isfinite(rel):
                    say(f"  d={d:<3d} {s:3s} {tgt:20s} CPF {fmt(a)} NC-CSF (PCA-{d}) {fmt(b)} ({rel:+.1f}%, z={z:.1f}, n={n})")
    lines = [r"\begin{tabular}{@{}r rrr rrr@{}}", r"\toprule",
             r"& \multicolumn{3}{c}{S8 (style $\times8$)} & \multicolumn{3}{c}{D (no style)}\\",
             r"\cmidrule(lr){2-4}\cmidrule(l){5-7}", r"$d$ & CPF & NC-CSF (PCA-$d$) & $\Delta$ (\%) & CPF & NC-CSF (PCA-$d$) & $\Delta$ (\%)\\",
             r"\midrule"]
    for d in DS:
        cells = []
        for s in ("S8", "D"):
            a, b, rel, z, n = res[(d, s, "RMST")]
            cells += [fmt(a), fmt(b), pct(rel, z)]
        lines.append(f"{d} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_dsweep_body.tex", "\n".join(lines) + "\n")
    if any(np.isfinite(v[0]) for v in res.values()):
        fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
        k = 0
        for s in ("S8", "D"):
            for tgt in TARGETS:
                for arm, idx in (("cpf_cca", 0), ("nccsf", 1)):
                    ys = [res[(d, s, tgt)][idx] for d in DS]
                    ax[k].plot(DS, ys, color=COLOR[arm], marker=MARK[arm], lw=2.2 if arm == "cpf_cca" else 1.4,
                               label="CPF (CCA-$d$)" if arm == "cpf_cca" else "NC-CSF (PCA-$d$)")
                ax[k].set_xscale("log", base=2)
                ax[k].set_xticks(DS)
                ax[k].set_xticklabels([str(d) for d in DS])
                ax[k].minorticks_off()
                ax[k].set_xlabel("proxy dimension $d$ per modality", fontsize=9)
                ax[k].set_title(f"{s}, {'RMST' if tgt == 'RMST' else 'survival probability'}: CATE RMSE", fontsize=10)
                ax[k].grid(True, color="#e6e6e6")
                k += 1
        h, lab = ax[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.08))
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(FIG / "fig_dsweep.pdf", bbox_inches="tight")
        fig.savefig(FIG / "fig_dsweep.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
def headline(root, name):
    d = root / "realdata" / f"bench_{name}"
    f = d / "headline.json"
    if not f.exists():
        return None
    return {(r["arm"], r["target"]): r for r in json.loads(f.read_text())["results"]}


def est(res, arm, tgt="survival.probability"):
    if not res or (arm, tgt) not in res:
        return None
    r = res[(arm, tgt)]
    c = r.get("ci_percentile")
    return (r["ate"], tuple(c) if (c is not None and len(c) == 2) else None)


def cell(e, nd=3, bold=False):
    if e is None:
        return PEND
    v, c = e
    s = f"$\\mathbf{{{v:+.{nd}f}}}$" if bold else f"${v:+.{nd}f}$"
    return s + (f" {{\\scriptsize$({c[0]:+.{nd}f}, {c[1]:+.{nd}f})$}}" if c else "")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("CPF_RESULTS", str(ROOT / "results")),
                    help="results root holding bench_<tag>/ and realdata/")
    a = ap.parse_args()
    root = Path(a.root).expanduser()
    say(f"# Synthetic sweeps and representation baselines, from {root}\n")
    reps_tables(root)
    phase(root)
    sweeps(root)
    outdirs()
    (SUM / "synthetic.md").write_text("\n".join(SUMMARY) + "\n")
    print(f"\nwritten {TAB}, {FIG} and {SUM / 'synthetic.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
