#!/usr/bin/env python3
"""The real-data table of the paper (MIMIC-IV and NHANES) from the runs' headline files.

    python scripts/report_real.py                                  # results/realdata/bench_*/headline.json
    python scripts/report_real.py --nhanes paper --mimic paper     # the published headline files in paper/realdata/

Writes paper/tables/tab_real_body.tex (the caption lives in the paper).  Columns: unadjusted, CSF with X only, NC-CSF
with hand-picked tabular proxies, NC-CSF with PCA proxies, CPF, and the RCT answer carried to the cohort.  The bundles
define five (MIMIC-IV) and four (NHANES) hand-picked pairings; the table shows, per database, the pairing farthest from
the RCT answers over its four cells (rank sum of |estimate - RCT point|; the statin point is the middle of the CTT
range): NHANES t3, MIMIC-IV t1.  Unadjusted RMST contrasts are Kaplan-Meier differences computed from the local bundles
and stored in <root>/realdata/unadjusted_km_rmst.json, so the table can be rebuilt without the data.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_synthetic import PEND, TAB, cell, est, headline, outdirs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KM_FILE = "unadjusted_km_rmst.json"
TG = ("survival.probability", "RMST")
HAND = ("t1", "t2", "t3", "t4", "t5")


def km_rmst_diff(root: Path, bundle: str, h: float, endpoint: str = ""):
    """Unadjusted RMST difference (treated - control) of the Kaplan-Meier curves up to h; endpoint '' = the bundle's own.
    Computed from the local bundle when it is available and stored in <root>/realdata/unadjusted_km_rmst.json, which is
    read otherwise."""
    key = f"{bundle}{'__' + endpoint if endpoint else ''}@{h:g}"
    f = root / "realdata" / KM_FILE
    cache = json.loads(f.read_text()) if f.exists() else {}
    try:
        from lifelines import KaplanMeierFitter
        from lifelines.utils import restricted_mean_survival_time
        sys.path.insert(0, str(ROOT))
        from cpf.realdata.common import load_bundle
        b, _ = load_bundle(bundle)
    except Exception:  # noqa: BLE001 -- bundle not on this machine
        v = cache.get(key)
        return None if v is None else (float(v), None)
    suf = f"__{endpoint}" if endpoint else ""
    A, T, E = (np.asarray(b[k]) for k in ("ana_A", f"ana_time{suf}", f"ana_event{suf}"))
    r = [restricted_mean_survival_time(KaplanMeierFitter().fit(T[A == a], E[A == a]), t=h) for a in (1, 0)]
    cache[key] = float(r[0] - r[1])
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(cache, indent=2, sort_keys=True) + "\n")
    return (cache[key], None)


def point_only(e):
    return None if e is None else (e[0], None)


def questions(nh: Path, mm: Path):
    """(database, label, {target: (main, hand-picked by version, csf_x source, unadjusted, RCT point, RCT text, nd)})"""
    qs = []
    for b, lab, pts, rct in (
            ("nhanes_supp", {"en": "Supplements"}, {"survival.probability": 0.0, "RMST": 0.0},
             {"survival.probability": (r"$\approx 0$",) * 2, "RMST": (r"$\approx 0$",) * 2}),
            ("nhanes_statin", {"en": "Statins"}, {"survival.probability": 0.022, "RMST": 1.3},
             {"survival.probability": ("$+0.014$ to $+0.030$", "$+0.014$ -- $+0.030$"),
              "RMST": ("$+0.8$ to $+1.8$", "$+0.8$ -- $+1.8$")})):
        main, alt = headline(nh, f"{b}_main_d8_raw"), headline(nh, f"{b}_main_d8")   # alt: same rows, holds csf_x
        hand = {k: headline(nh, f"{b}_tab_{k}_main_d8") for k in HAND}
        cells = {}
        for t, tl, nd in (("survival.probability", {"en": r"Surv.\ prob.\ (10 y)"}, 3),
                          ("RMST", {"en": "RMST (months)"}, 2)):
            naive = point_only(est(main, "naive_km", t)) if t != "RMST" else km_rmst_diff(nh, b, 120.0)
            cells[t] = dict(lab=tl, nd=nd, naive=naive, csfx=est(main, "csf_x", t) or est(alt, "csf_x", t),
                            pca=est(main, "nccsf", t), cpf=est(main, "cpf_cca", t), pt=pts[t], rct=rct[t],
                            hand={k: est(h, "nccsf_tabular", t) for k, h in hand.items() if h})
        qs.append(("nhanes", lab, cells))
    for ep, lab, h, ptxt in (
            ("", {"en": r"Warfarin $\to$ death"}, 360.0,
             {"survival.probability": ("$+0.011$ to $+0.093$", "$+0.011$ -- $+0.093$"),
              "RMST": ("$+2.5$ to $+21.9$", "$+2.5$ -- $+21.9$")}),
            ("stroke", {"en": r"Warfarin $\to$ stroke"}, 243.0,
             {"survival.probability": ("$+0.0077$ to $+0.0124$", "$+0.0077$ -- $+0.0124$"),
              "RMST": ("$+1.15$ to $+1.86$", "$+1.15$ -- $+1.86$")})):
        s = f"_{ep}" if ep else ""
        main = headline(mm, f"mimic_af{s}_main_d8_raw")
        hand = {k: headline(mm, f"mimic_af_{k}{s}_main_d8") for k in HAND}
        bench = json.loads((mm / "realdata" / f"bench_mimic_af{s}_main_d8_raw" / "headline.json").read_text())
        cells = {}
        for t, tl, nd in (("survival.probability", {"en": rf"Surv.\ prob.\ ({h:.0f} d)"},
                           4 if ep else 3),
                          ("RMST", {"en": "RMST (days)"}, 2)):
            naive = point_only(est(main, "naive_km", t)) if t != "RMST" else km_rmst_diff(mm, "mimic_af", h, ep)
            cells[t] = dict(lab=tl, nd=nd, naive=naive, csfx=est(main, "csf_x", t), pca=est(main, "nccsf", t),
                            cpf=est(main, "cpf_cca", t), pt=bench["benchmark"]["cohort_km"]["point"][t], rct=ptxt[t],
                            hand={k: est(hh, "nccsf_tabular", t) for k, hh in hand.items() if hh})
        qs.append(("mimic", lab, cells))
    return qs


def farthest(qs, db):
    """The hand-picked version with the smallest rank sum of distance-rank (1 = farthest) over the database's cells."""
    cells = [c for d, _, cs in qs if d == db for c in cs.values()]
    ks = [k for k in HAND if all(c["hand"].get(k) for c in cells)]
    rs = {k: 0 for k in ks}
    for c in cells:
        for i, k in enumerate(sorted(ks, key=lambda k: -abs(c["hand"][k][0] - c["pt"]))):
            rs[k] += i + 1
    print(f"  {db}: rank sums {rs}")
    return min(ks, key=lambda k: rs[k])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nhanes", default=str(Path(__file__).resolve().parents[1] / "results"))
    ap.add_argument("--mimic", default=str(Path(__file__).resolve().parents[1] / "results"))
    ap.add_argument("--targets", default="RMST",
                    help="targets shown in the table (the paper shows RMST); the hand-picked pairing is chosen over both")
    a = ap.parse_args()
    show = tuple(t for t in TG if t in a.targets.split())
    qs = questions(Path(a.nhanes).expanduser(), Path(a.mimic).expanduser())
    pick = {db: farthest(qs, db) for db in ("nhanes", "mimic")}
    print(f"  hand-picked pairing shown: {pick}")
    heads = {"en": r"& & Unadjusted & CSF ($X$ only) & NC-CSF (hand-picked) & NC-CSF (PCA) & \textbf{CPF} & RCT\\"}
    dbl = {"nhanes": {"en": "NHANES 2003--2006: dietary recall (treatment side), accelerometry (outcome side)"},
           "mimic": {"en": "MIMIC-IV, atrial fibrillation: clinical notes (treatment side), 12-lead ECG (outcome side)"}}
    for lang in ("en",):
        lines = [r"\begin{tabular}{@{}ll rrrrr c@{}}", r"\toprule", heads[lang]]
        last = None
        for db, lab, cells in sorted(qs, key=lambda q: q[0] != "mimic"):   # MIMIC-IV first, as in the text
            if db != last:
                lines += [r"\midrule", rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{{dbl[db][lang]}}}}}\\"]
                last = db
            else:
                lines.append(r"\cmidrule(l){2-8}")
            for t in show:
                c = cells[t]
                nd = c["nd"]
                first = lab[lang] if t == show[0] else ""
                rct = c["rct"][0]
                naive = PEND if c["naive"] is None else f"${c['naive'][0]:+.{nd}f}$"
                ests = (c["csfx"], c["hand"].get(pick[db]), c["pca"], c["cpf"])
                # the interval goes on its own line under the estimate, so the table keeps a readable width
                lines.append(f"{first} & {c['lab'][lang]} & {naive} & "
                             + " & ".join(cell(None if e is None else (e[0], None), nd, bold=(i == 3)) for i, e in enumerate(ests))
                             + f" & {rct}" + r"\\")
                lines.append(" & & & " + " & ".join("" if e is None or e[1] is None else
                                                     f"{{\\tiny$({e[1][0]:+.{nd}f}, {e[1][1]:+.{nd}f})$}}" for e in ests)
                             + r" & \\[1pt]")
                if lang == "en":
                    d = {k: abs(v[0] - c["pt"]) for k, v in (("csfx", c["csfx"]), ("hand", c["hand"][pick[db]]),
                                                            ("pca", c["pca"]), ("cpf", c["cpf"]))}
                    print(f"  {db:6s} {lab['en']:22s} {t:20s} |d| " + "  ".join(f"{k} {v:.4f}" for k, v in d.items()))
        lines += [r"\bottomrule", r"\end{tabular}"]
        outdirs()
        (TAB / "tab_real_body.tex").write_text("\n".join(lines) + "\n")
    print(f"  wrote {TAB}/tab_real_body.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
