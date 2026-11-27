#!/usr/bin/env python3
"""Figure 1(b) of the paper: the CPF pipeline, drawn at its printed size.

The figure sits in a 0.625\\textwidth minipage of the two-column layout (4.22 in), so it is drawn at exactly
that width and saved without cropping: every font size below is the size on the page (words in Arial, symbols in
STIX italic so that they match the paper's math).

Style (after the pipeline figures of CLIP, BLIP-2, Barlow Twins and Genie): white background, one dashed divider
between the stages, square corners, straight orthogonal arrows, no pictograms, and a single accent colour for what
CPF learns (the X-conditional ridge CCA, the maps a, b and their transfer to Stage 2).

Every element follows Algorithm 1: Stage 1 sees only (M_z, M_w, X); B and lambda are chosen without labels;
the fixed maps give Z~ = a(M_z) and W~ = b(M_w); NC-CSF uses (X, A, T~, Delta) and returns the CATE.

  python scripts/make_pipeline_figure.py      # -> paper/figures/cpf_pipeline.pdf
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import PathPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "paper" / "figures" / "cpf_pipeline.pdf"
W_IN, H_IN = 4.22, 1.70                              # printed size; 1 data unit = 1 pt
MAIN, SUB, HEAD = 9.0, 8.0, 9.5                      # point sizes on the page
INK, LINE, MUTED = "#1f2933", "#4b5563", "#6b7280"
GRID, CELL, DICT = "#9aa1ab", "#e3e6ea", "#6b7280"
AC, AC_L = "#2e5c9a", "#e4ecf6"                      # the single accent: what CPF learns

plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "stix", "pdf.fonttype": 42,
                     "axes.unicode_minus": False})


def main() -> None:
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=72)
    ax = fig.add_axes((0, 0, 1, 1))
    W, H = W_IN * 72, H_IN * 72
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def txt(x, y, s, size=MAIN, color=INK, weight="normal", ha="center", z=6):
        return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va="center", zorder=z)

    def width(t) -> float:
        return t.get_window_extent(fig.canvas.get_renderer()).width

    def box(x, y, w, h, fc="white", ec=INK, lw=0.9, z=2):
        ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z, joinstyle="miter"))

    def arrow(pts, color=LINE, lw=0.85, L=4.0, ls="-", head=True, z=4):
        """Straight orthogonal polyline through `pts`, with a filled arrowhead at the end."""
        P = [np.asarray(p, float) for p in pts]
        d = (P[-1] - P[-2]) / np.linalg.norm(P[-1] - P[-2])
        end = P[-1] - d * (L * 0.85) if head else P[-1]
        verts = [tuple(p) for p in P[:-1]] + [tuple(end)]
        codes = [MPath.MOVETO] + [MPath.LINETO] * (len(verts) - 1)
        ax.add_patch(PathPatch(MPath(verts, codes), fc="none", ec=color, lw=lw, ls=ls, zorder=z, capstyle="butt",
                               joinstyle="round"))
        if head:
            n = np.array([-d[1], d[0]])
            base = P[-1] - d * L
            ax.add_patch(Polygon([tuple(P[-1]), tuple(base + n * 1.9), tuple(base - n * 1.9)], closed=True, fc=color,
                                 ec="none", zorder=z + 0.5))

    ZY, WY, MY = 80.0, 36.0, 58.0                    # treatment-side rail, outcome-side rail, their midline
    PZ, PW = MY + 7.0, MY - 7.0                      # input ports of the CCA block and of NC-CSF

    # -------------------------------------------------------------- stage titles and divider
    ax.plot([180.0, 180.0], [4.0, H - 4.0], color=GRID, lw=0.7, ls=(0, (3.0, 2.2)), zorder=1)
    txt(4.0, H - 10.5, "(1)  Proxy learning", size=HEAD, weight="bold", ha="left")
    txt(185.0, H - 10.5, "(2)  Estimation", size=HEAD, weight="bold", ha="left")

    # -------------------------------------------------------------- Stage 1: modalities -> dictionaries
    in_x, sx0, cw, nc = 6.0, 51.0, 4.0, 6           # input label x, dictionary strip origin, cell width, cells
    rng = np.random.default_rng(5)
    for y, name, lab in ((ZY, "Notes $M_z$", "$D_z$"), (WY, "ECG $M_w$", "$D_w$")):
        t = txt(in_x, y, name, ha="left")
        for i, v in enumerate(rng.uniform(0.0, 1.0, nc)):
            ax.add_patch(Rectangle((sx0 + i * cw, y - 4.0), cw, 8.0, fc=DICT, alpha=0.18 + 0.5 * v, ec=GRID,
                                   lw=0.55, zorder=5))
        txt(sx0 + nc * cw / 2, y + 12.0, lab)
        arrow([(in_x + width(t) + 2.0, y), (sx0 - 0.8, y)])

    # -------------------------------------------------------------- Stage 1: X-conditional ridge CCA
    mx0, mx1, my0, my1 = 84.0, 175.0, 25.0, 97.0
    box(mx0, my0, mx1 - mx0, my1 - my0, ec=AC, lw=1.1)
    mcx = (mx0 + mx1) / 2
    txt(mcx, 84.3, "$X$-conditional", weight="bold")
    txt(mcx, 73.6, "ridge CCA", weight="bold")
    tl = txt(mcx, my1, "label-free $B, \\lambda$", size=SUB, color=AC, z=7)
    tlw = width(tl) + 8.0
    box(mcx - tlw / 2, my1 - 5.75, tlw, 11.5, ec=AC, lw=0.8, z=6)
    sx_end = sx0 + nc * cw
    arrow([(sx_end + 0.5, ZY), (sx_end + 3.5, ZY), (sx_end + 3.5, PZ), (mx0, PZ)])
    arrow([(sx_end + 0.5, WY), (sx_end + 3.5, WY), (sx_end + 3.5, PW), (mx0, PW)])
    txt(mcx, 9.5, "$X$")                             # Stage 1 conditions on X
    arrow([(mcx, 15.0), (mcx, my0)])
    # contrastive matrix: rows a(.) of units (notes side), columns b(.) (ECG side); diagonal = positive pairs
    c, n, gap = 6.5, 4, 1.6
    probe = txt(-50, -50, "negative", size=SUB)
    legend_w = 6.0 + 2.5 + width(probe)
    probe.remove()
    bx0 = mcx - (5.0 + 2.0 + c + gap + n * c + 6.5 + legend_w) / 2
    col_x = bx0 + 7.0
    gx0, gy0 = col_x + c + gap, 31.5
    for i in range(n):
        for j in range(n):
            ax.add_patch(Rectangle((gx0 + j * c, gy0 + (n - 1 - i) * c), c, c, fc=AC if i == j else "white",
                                   ec=GRID, lw=0.55, zorder=4.2 if i == j else 4))
    for k in range(n):
        ax.add_patch(Rectangle((col_x, gy0 + (n - 1 - k) * c), c, c, fc=CELL, ec=GRID, lw=0.55, zorder=4))
        ax.add_patch(Rectangle((gx0 + k * c, gy0 + n * c + gap), c, c, fc=CELL, ec=GRID, lw=0.55, zorder=4))
    txt(bx0 + 2.5, gy0 + n * c / 2, "$a$", color=AC)
    txt(gx0 - gap - c / 2, gy0 + n * c + gap + c / 2, "$b$", color=AC)
    lgx = gx0 + n * c + 6.5
    for yy, fc, s in ((gy0 + n * c * 0.74, AC, "positive"), (gy0 + n * c * 0.26, "white", "negative")):
        ax.add_patch(Rectangle((lgx, yy - 3.0), 6.0, 6.0, fc=fc, ec=GRID if fc == "white" else "none", lw=0.55,
                               zorder=4))
        txt(lgx + 8.5, yy, s, size=SUB, ha="left")

    # -------------------------------------------------------------- Stage 2: fixed maps -> proxies
    in2, ex, ew = 187.0, 208.0, 15.0                 # input label x, map (trapezoid) x0 and width
    for y, m, f, prox in ((ZY, "$M_z$", "$a$", "$\\tilde Z$"), (WY, "$M_w$", "$b$", "$\\tilde W$")):
        t = txt(in2, y, m, ha="left")
        arrow([(in2 + width(t) + 2.0, y), (ex - 0.6, y)])
        ax.add_patch(Polygon([(ex, y - 8.5), (ex + ew, y - 5.5), (ex + ew, y + 5.5), (ex, y + 8.5)], closed=True,
                             fc=AC_L, ec=AC, lw=0.9, zorder=5, joinstyle="miter"))
        txt(ex + ew * 0.45, y - 0.2, f, color=AC)
        arrow([(ex + ew + 0.5, y), (229.5, y)])
        txt(235.0, y, prox)
    bus_x, dash = ex + ew / 2, (0, (2.6, 1.7))      # the maps learned in Stage 1, applied unchanged
    arrow([(mx1, MY), (bus_x, MY)], color=AC, ls=dash, head=False)
    arrow([(bus_x, MY), (bus_x, ZY - 7.6)], color=AC, ls=dash, L=3.6)
    arrow([(bus_x, MY), (bus_x, WY + 7.6)], color=AC, ls=dash, L=3.6)
    txt((mx1 + bus_x) / 2 - 1.0, MY + 5.0, "fixed $a, b$", size=SUB, color=AC)

    # -------------------------------------------------------------- Stage 2: NC-CSF -> CATE
    nx0, nx1 = 250.0, 298.0
    box(nx0, MY - 15.0, nx1 - nx0, 30.0)
    ncx = (nx0 + nx1) / 2
    txt(ncx, MY + 5.4, "NC-CSF", weight="bold")
    txt(ncx, MY - 6.2, "bridges $h, q$", size=SUB, color=MUTED)
    arrow([(241.0, ZY), (245.0, ZY), (245.0, PZ), (nx0, PZ)])
    arrow([(241.0, WY), (245.0, WY), (245.0, PW), (nx0, PW)])
    txt(ncx, 90.0, "$X, A, \\tilde T, \\Delta$", size=SUB + 0.5)
    arrow([(ncx, 84.0), (ncx, MY + 15.0)])
    arrow([(ncx, MY - 15.0), (ncx, 27.5)])
    box(nx0, 12.0, nx1 - nx0, 15.5, fc="#eef0f3", z=5)
    txt(ncx, 19.6, "CATE $\\hat\\tau(x)$")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, metadata={"CreationDate": None})   # no tight bbox: the page size is the printed size
    print("written", OUT)


if __name__ == "__main__":
    main()
