#!/usr/bin/env python3
"""Raw records versus learned proxies -> the appendix tables and a plain-text summary.

    python scripts/report_raw_proxies.py                 # from results/ (rows.jsonl of the runs)
    python scripts/report_raw_proxies.py --root paper    # from the published per-dataset metrics in paper/runs/

Writes paper/tables/tab_rawproxy_{rmst,sp,continuous,binary}_body.tex and paper/summaries/raw_proxies.md.
Per estimator (NC-CSF for survival, NC-CF for the continuous and binary outcomes): CPF's 8 + 8 canonical variates,
PCA-8 of the same dictionaries, the full raw dictionary uncompressed, and the true U, on the 120 d-sweep datasets
(S8 and D).  Statistics as scripts/report_synthetic.py: per-dataset metrics averaged over the datasets where every arm
of the estimator finished; Delta = change of the mean versus CPF with the same estimator; dagger = |z| < 2 for the
paired difference.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_synthetic import SUM, TAB, complete, fmt, iter_records, load_rows, outdirs, paired, pct  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ("S8", "D")
CPF = r"\textbf{CPF} (8 + 8)"
SURVIVAL = {"NC-CSF": ("cpf_cca", [("cpf_cca", CPF), ("nccsf", "PCA (8 + 8)"), ("nccsf_dict", "Raw, uncompressed"),
                                   ("nccsf_oracle", "True $U$")])}
GENERAL = {"NC-CF": ("ncf_cca", [("ncf_cca", CPF), ("ncf_pca", "PCA (8 + 8)"), ("ncf_dict", "Raw, uncompressed"),
                                 ("ncf_oracle", "True $U$")])}
SUMMARY: list[str] = []


def say(s=""):
    SUMMARY.append(s)
    print(s)


def load_general(root: Path) -> pd.DataFrame:
    """Rows of the continuous / binary runs on the d-sweep datasets."""
    recs = []
    for run in ("general_rawproxy", "general_rawproxy_dict"):
        for r in iter_records(root, run):
            recs.append({"case": r["case_id"], "setting": r["setting_id"], "rep": r["rep"], "target": r["target"],
                         "arm": r["arm"], "rmse": r["test_rmse"], "mae": r["test_mae"], "absbias": abs(r["test_bias"])})
    df = pd.DataFrame(recs)
    return df.drop_duplicates(["case", "setting", "rep", "target", "arm"], keep="last") if len(df) else df


def family_rows(df, target, ref, arms, setting):
    """Rows of the datasets where every available arm of the estimator finished."""
    st = df[(df.setting == setting) & (df.target == target)]
    fam = [x for x, _ in arms if x in set(st.arm)]
    return complete(st, fam) if ref in fam else st.iloc[0:0]


def table(df: pd.DataFrame, target: str, families: dict) -> str:
    lines = [r"\begin{tabular}{@{}ll rrr rrr@{}}", r"\toprule",
             r"& & \multicolumn{3}{c}{S8 (style $\times8$)} & \multicolumn{3}{c}{D (no style)}\\",
             r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
             r"Estimator & Proxies & RMSE & \Bias & $\Delta$ (\%) & RMSE & \Bias & $\Delta$ (\%)\\"]
    for fam, (ref, arms) in families.items():
        lines.append(r"\midrule")
        cols = {s: family_rows(df, target, ref, arms, s) for s in SETTINGS}
        for i, (arm, label) in enumerate(arms):
            cells = []
            for s in SETTINGS:
                sub = cols[s]
                if sub.empty or arm not in set(sub.arm):
                    cells += [fmt(None)] * 3
                    continue
                r = sub[sub.arm == arm]
                if arm == ref:
                    cells += [r"\textbf{" + fmt(r.rmse.mean()) + "}", fmt(r.absbias.mean()), "--"]
                else:
                    m, _, rel, z, _ = paired(sub, arm, ref, "rmse")
                    cells += [fmt(m), fmt(r.absbias.mean()), pct(rel, z)]
            lines.append(f"{fam if i == 0 else ''} & {label} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def summary(df: pd.DataFrame, targets, families: dict):
    for target in targets:
        say(f"== {target}")
        for s in SETTINGS:
            sub = df[(df.setting == s) & (df.target == target)]
            if sub.empty:
                say(f"  {s}: no rows")
                continue
            say(f"  {s}: datasets per arm " + ", ".join(f"{a} {n}" for a, n in sub.groupby("arm").size().items()))
            for fam, (ref, arms) in families.items():
                for arm, label in arms:
                    if arm == ref:
                        continue
                    m, mr, rel, z, n = paired(complete(sub, [ref, arm]), arm, ref, "rmse")
                    if n >= 3:
                        say(f"    {fam:6s} {label:20s} RMSE {m:.4f} vs CPF {mr:.4f}  {rel:+.1f}%  z={z:+.1f}  (n={n})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT / "results",
                    help="results root (the runs), or paper/ for the published per-dataset metrics")
    a = ap.parse_args()
    root = a.root.expanduser()
    cols = ["case", "setting", "rep", "target", "arm", "rmse", "mae", "absbias"]
    surv = pd.concat([load_rows(root, "rawproxy_raw"), load_rows(root, "rawproxy_dict_raw")], ignore_index=True)
    gen = load_general(root)
    surv = surv if len(surv) else pd.DataFrame(columns=cols)
    gen = gen if len(gen) else pd.DataFrame(columns=cols)
    print(f"rows: survival {len(surv)}, continuous / binary {len(gen)} under {root}")
    outdirs()
    for df, fams, targets in ((surv, SURVIVAL, (("RMST", "rmst"), ("survival.probability", "sp"))),
                              (gen, GENERAL, (("continuous", "continuous"), ("binary", "binary")))):
        for target, tag in targets:
            (TAB / f"tab_rawproxy_{tag}_body.tex").write_text(table(df, target, fams))
    say("### survival (NC-CSF)")
    summary(surv, ("RMST", "survival.probability"), SURVIVAL)
    say("### continuous / binary (NC-CF)")
    summary(gen, ("continuous", "binary"), GENERAL)
    (SUM / "raw_proxies.md").write_text("\n".join(SUMMARY) + "\n")
    print(f"wrote {TAB}/tab_rawproxy_*_body.tex and {SUM}/raw_proxies.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
