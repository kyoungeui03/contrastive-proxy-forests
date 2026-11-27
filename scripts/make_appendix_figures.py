#!/usr/bin/env python3
"""Appendix figures of the paper, in the style of the NC-CSF paper (line plots over n / p_x, boxplots over settings).

  # boxplots over settings, and the scale sweeps recomputed from the same per-dataset rows
  #   (case_id, setting_id, rep, target, arm, rmse, mae, bias; default paper/data/synthetic_rows.csv):
  python scripts/make_appendix_figures.py
  # scale sweeps from group means (setting, arm, target, metric, value):
  python scripts/make_appendix_figures.py --sweep-csv paper/data/sweep_means.csv
Writes paper/figures/fig_scale_n.pdf, fig_scale_px.pdf, fig_box_<target>.pdf.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
plt.rcParams.update({"font.family": "Helvetica Neue", "mathtext.fontset": "stixsans", "svg.fonttype": "none",
                     "axes.edgecolor": "#b0b0b0", "axes.linewidth": 0.8})
# arm -> (label, colour, marker, linestyle); NC-CSF paper palette (tab10) with CPF added in red
ARMS = {"grf_cov": ("GRF-cov", "#1f77b4", "s", "-"),
        "nccsf": ("NC-CSF (PCA)", "#ff7f0e", "o", "-"),
        "cpf_cca_nox": ("CPF w/o X-cond.", "#9467bd", "v", "--"),
        "cpf_cca": ("CPF (ours)", "#d62728", "D", "-"),
        "nccsf_oracle": ("NC-CSF oracle", "#2ca02c", "^", "-")}
METRICS = {"rmse": "RMSE", "mae": "MAE", "absbias": "|Bias|"}
TARGETS = {"RMST": "RMST", "survival.probability": "Survival probability"}
N_SWEEP = {"N1000": 1000, "D": 3000, "N8000": 8000}
X_SWEEP = {"X2": 2, "D": 5, "X10": 10, "X20": 20, "X40": 40}
GROUP_A = ["S8", "HT3S", "HBIS", "HALL"]
GROUP_B = ["D", "HV", "HLOW", "RARE", "EMOD", "MULTI", "MISS"]
BOX_ARMS = ["grf_cov", "nccsf", "cpf_cca", "nccsf_oracle"]
STRONG = (1, 3, 5, 7, 9, 11)


def style(ax):
    ax.grid(True, color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8.5)


def sweep_figure(means: pd.DataFrame, sweep: dict, xlabel: str, name: str, logx: bool) -> Path:
    """means: setting, arm, target, metric, value.  2 x 3 grid: rows = targets, columns = metrics."""
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.4))
    for i, (tg, tlab) in enumerate(TARGETS.items()):
        for j, (mt, mlab) in enumerate(METRICS.items()):
            ax = axes[i, j]
            style(ax)
            for arm, (lab, col, mk, ls) in ARMS.items():
                d = means[(means.target == tg) & (means.metric == mt) & (means.arm == arm) & means.setting.isin(sweep)]
                if d.empty:
                    continue
                x = d.setting.map(sweep).to_numpy()
                o = np.argsort(x)
                ax.plot(x[o], d.value.to_numpy()[o], color=col, marker=mk, ls=ls, lw=2.0 if arm == "cpf_cca" else 1.4,
                        ms=5.5 if arm == "cpf_cca" else 4.5, label=lab, zorder=3 if arm == "cpf_cca" else 2)
            if logx:
                ax.set_xscale("log")
            ax.set_xticks(sorted(sweep.values()))
            ax.set_xticklabels([f"{v:,}" for v in sorted(sweep.values())])
            ax.minorticks_off()
            ax.set_title(f"{tlab}: {mlab}", fontsize=10)
            if i == 1:
                ax.set_xlabel(xlabel, fontsize=9.5)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    p = OUT / f"{name}.pdf"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(p.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return p


def box_figure(rows: pd.DataFrame, target: str) -> Path:
    """Per setting, one box per method over the per-case means (cases x reps averaged within case), NC-CSF style."""
    settings = GROUP_A + GROUP_B
    fig, axes = plt.subplots(3, 1, figsize=(12.0, 9.0), sharex=True)
    width = 0.8 / len(BOX_ARMS)
    for k, (mt, mlab) in enumerate(METRICS.items()):
        ax = axes[k]
        style(ax)
        d = rows[(rows.target == target) & rows.setting_id.isin(settings)]
        per_case = d.groupby(["setting_id", "case_id", "arm"])[mt].mean().reset_index()
        for a, arm in enumerate(BOX_ARMS):
            lab, col, *_ = ARMS[arm]
            data = [per_case[(per_case.setting_id == s) & (per_case.arm == arm)][mt].to_numpy() for s in settings]
            pos = np.arange(len(settings)) - 0.4 + width * (a + 0.5)
            bp = ax.boxplot(data, positions=pos, widths=width * 0.85, patch_artist=True, showfliers=True,
                            flierprops={"marker": ".", "markersize": 3, "markeredgecolor": "#8a8a8a"},
                            medianprops={"color": "#333333", "lw": 1.0}, whiskerprops={"color": "#8a8a8a"},
                            capprops={"color": "#8a8a8a"})
            for b in bp["boxes"]:
                b.set_facecolor(col)
                b.set_alpha(0.55 if arm != "cpf_cca" else 0.8)
                b.set_edgecolor(col)
            ax.plot([], [], color=col, lw=8, alpha=0.6, label=lab)
        ax.axvline(len(GROUP_A) - 0.5, color="#b0b0b0", lw=1.0, ls=(0, (3, 3)))
        ax.set_ylabel(mlab, fontsize=10)
        if k == 0:
            ax.text(len(GROUP_A) / 2 - 0.5, 1.02, "Group A (modality-specific style)", transform=ax.get_xaxis_transform(),
                    ha="center", fontsize=9.5, color="#555555")
            ax.text(len(GROUP_A) + len(GROUP_B) / 2 - 0.5, 1.02, "Group B (baseline and survival realism)",
                    transform=ax.get_xaxis_transform(), ha="center", fontsize=9.5, color="#555555")
    axes[-1].set_xticks(np.arange(len(settings)))
    axes[-1].set_xticklabels(settings, fontsize=9)
    axes[-1].set_xlabel("Setting", fontsize=10)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    p = OUT / f"fig_box_{'rmst' if target == 'RMST' else 'sp'}.pdf"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(p.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return p


def means_from_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Sweep means over the strong cases (the D reference keeps strong cases only, as the sweeps do)."""
    sw = rows[rows.setting_id.isin(set(N_SWEEP) | set(X_SWEEP)) & rows.case_id.isin(STRONG)]
    m = sw.groupby(["setting_id", "arm", "target"])[list(METRICS)].mean().reset_index()
    m = m.melt(id_vars=["setting_id", "arm", "target"], var_name="metric", value_name="value")
    return m.rename(columns={"setting_id": "setting"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-csv", default=None)
    ap.add_argument("--rows-csv", default=None)
    args = ap.parse_args()
    if not (args.sweep_csv or args.rows_csv):
        args.rows_csv = str(ROOT / "paper" / "data" / "synthetic_rows.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    means = None
    if args.rows_csv:
        rows = pd.read_csv(args.rows_csv)
        rows["absbias"] = rows["bias"].abs()
        for tg in TARGETS:
            print("written", box_figure(rows, tg))
        means = means_from_rows(rows)
    if means is None:
        means = pd.read_csv(args.sweep_csv)
    print("written", sweep_figure(means, N_SWEEP, "Training sample size n", "fig_scale_n", logx=True))
    print("written", sweep_figure(means, X_SWEEP, "Covariate dimension $p_x$", "fig_scale_px", logx=False))


if __name__ == "__main__":
    main()
