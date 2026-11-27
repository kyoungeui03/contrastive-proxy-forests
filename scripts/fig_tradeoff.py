#!/usr/bin/env python3
"""Figure 3 of the paper: how much to compress, and how much unlabeled data (RMST CATE RMSE).

  (a, b) proxy dimension d = 2..32 (the d sweep) with the uncompressed raw dictionary at the end of the axis
         (raw-vs-compressed run on the same 120 d-sweep datasets), S8 and D; dashed line = NC-CSF with the true U
  (c)    unlabeled pool size 500..10,000 on the S8 design (the pool sweep); CSF-X is off the scale

    python scripts/fig_tradeoff.py                 # from results/ (the runs)
    python scripts/fig_tradeoff.py --root paper    # from the published per-dataset metrics

Writes paper/figures/fig_tradeoff.pdf and prints every plotted number.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_synthetic import COLOR, DS, FIG, MARK, POOL, complete, load_rows, outdirs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TGT = "RMST"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT / "results",
                    help="results root (the runs), or paper/ for the published per-dataset metrics")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # proxy dimension: CPF and PCA at each d, from the d sweep
    sweep = {}
    for d in DS:
        dd = complete(load_rows(a.root, f"dsweep_d{d}_raw"), ["nccsf", "cpf_cca"])
        for s in ("S8", "D"):
            sub = dd[(dd.setting == s) & (dd.target == TGT)]
            sweep[(d, s)] = {arm: sub[sub.arm == arm].rmse.mean() for arm in ("cpf_cca", "nccsf")}
    # raw dictionary and the oracle on the same datasets, from the raw-vs-compressed run
    raw = load_rows(a.root, "rawproxy_dict_raw")
    light = load_rows(a.root, "rawproxy_raw")
    both = complete(pd.concat([light, raw]), ["cpf_cca", "nccsf_dict", "nccsf_oracle"])
    end = {}
    for s in ("S8", "D"):
        sub = both[(both.setting == s) & (both.target == TGT)]
        end[s] = {arm: sub[sub.arm == arm].rmse.mean() for arm in ("cpf_cca", "nccsf_dict", "nccsf_oracle")}
        end[s]["n"] = sub[sub.arm == "nccsf_dict"].shape[0]
    # pool size
    arms = ["nccsf_oracle", "nccsf", "cpf_cca", "csf_x"]
    pool = complete(load_rows(a.root, "pool_sweep_raw"), arms)
    pts = {}
    for sid, m in POOL.items():
        sub = pool[(pool.setting == sid) & (pool.target == TGT)]
        pts[m] = {arm: sub[sub.arm == arm].rmse.mean() for arm in arms}

    for s in ("S8", "D"):
        print(s, " ".join(f"d={d}: CPF {sweep[(d, s)]['cpf_cca']:.4f} PCA {sweep[(d, s)]['nccsf']:.4f}" for d in DS))
        print(f"   raw {end[s]['nccsf_dict']:.4f}  oracle {end[s]['nccsf_oracle']:.4f}  CPF d=8 here {end[s]['cpf_cca']:.4f}"
              f"  (n={end[s]['n']})")
    for m, v in pts.items():
        print(f"pool {m:>6,}: " + "  ".join(f"{k} {x:.4f}" for k, x in v.items()))

    plt.rcParams.update({"font.size": 8.5})
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 2.75), gridspec_kw={"width_ratios": [1.15, 1.15, 1]})
    xs = list(range(len(DS)))
    xr = len(DS) + 0.6                                     # the raw dictionary, past an axis break
    for k, s in enumerate(("S8", "D")):
        g = ax[k]
        g.plot(xs, [sweep[(d, s)]["nccsf"] for d in DS], color=COLOR["nccsf"], marker=MARK["nccsf"], lw=1.4,
               label="NC-CSF (PCA-$d$)")
        g.plot(xs, [sweep[(d, s)]["cpf_cca"] for d in DS], color=COLOR["cpf_cca"], marker=MARK["cpf_cca"], lw=2.2,
               label="CPF (CCA-$d$)")
        g.plot([xr], [end[s]["nccsf_dict"]], color="black", marker="s", ls="none", ms=6, label="raw dictionary")
        g.axhline(end[s]["nccsf_oracle"], color=COLOR["nccsf_oracle"], ls="--", lw=1.2, label="true $U$")
        g.axvline(len(DS) - 0.2, color="#bbbbbb", lw=0.8, ls=":")
        g.set_xticks(xs + [xr])
        g.set_xticklabels([str(d) for d in DS] + ["raw"])
        g.set_xlim(-0.4, xr + 0.5)
        g.set_ylim(0.0, 0.105)
        g.set_xlabel("proxy dimension $d$ per modality")
        g.set_title(("(a) S8 (style $\\times8$)" if s == "S8" else "(b) D (no style)") + ": CATE RMSE", fontsize=9)
        g.grid(True, color="#e6e6e6")
    g = ax[2]
    ms = list(POOL.values())
    for arm, lab in (("nccsf_oracle", "true $U$"), ("nccsf", "NC-CSF (PCA)"), ("cpf_cca", "CPF")):
        g.plot(ms, [pts[m][arm] for m in ms], color=COLOR[arm], marker=None if arm == "nccsf_oracle" else MARK[arm],
               lw=2.2 if arm == "cpf_cca" else 1.2 if arm == "nccsf_oracle" else 1.4,
               ls="--" if arm == "nccsf_oracle" else "-", label=lab)
    g.set_xscale("log")
    g.set_xticks(ms)
    g.set_xticklabels([f"{m:,}" for m in ms])
    g.minorticks_off()
    g.set_ylim(0.0, 0.06)
    g.set_xlabel("unlabeled pool size")
    g.set_title("(c) S8: CATE RMSE vs. pool size", fontsize=9)
    g.grid(True, color="#e6e6e6")
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    outdirs()
    fig.savefig(FIG / "fig_tradeoff.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    print("wrote", FIG / "fig_tradeoff.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
