#!/usr/bin/env python3
"""Is the largest variation in MIMIC-IV notes and ECGs style or patient state?  (local; aggregate output only)

For the AF warfarin bundle (mimic_af), Stage 1 is rebuilt exactly as the paper run (raw-input dictionaries, pool only,
d = 8, seed 20261024) and every analysis row gets its PCA-8 and CPF (CCA-8) proxies.  Each proxy direction is then
explained, by 5-fold cross-validated ridge regression on the analysis rows, with
  content  patient state: the 21 covariates X and the pre-admission labs (platelets, albumin, ALT, AST + indicators);
           for the ECG also the machine-measured physiology (RR interval, P/QRS/T timing, axes)
  style    recording conditions: ECG cart (device), bandwidth and filter setting; for the notes, the composition of the
           documentation (number of radiology reports, prior discharge summaries, total length, exam types)
and the share of style is reported as the gain over content (partial R^2), so that style correlated with severity
(e.g. a portable chest film, an ICU cart) is not counted as style.  Dictionary-level shares use every dictionary column.

  python scripts/realdata/mimic_style_check.py            # ~10 min on a laptop (ECG autoencoder)
Writes results/realdata/mimic_style_check.json.  Prints and stores aggregates only (no row-level data, no text).
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cpf.mimic.ecg import WINDOWS as ECG_WINDOWS, choose_one, match_records   # noqa: E402
from cpf.mimic.notes import WINDOWS as NOTE_WINDOWS                           # noqa: E402
from cpf.paths import mimic_ecg_root, mimic_note_root                         # noqa: E402
from cpf.realdata.common import load_bundle                                   # noqa: E402
from cpf.representations import RepConfig, build_representations              # noqa: E402

ECG_ROOT = mimic_ecg_root()
NOTE_ROOT = mimic_note_root()
COHORT = ROOT / "results/mimic/cohorts/mimic_af_warfarin_death.csv"
OUT = ROOT / "results/realdata/mimic_style_check.json"
SEED, D = 20261024, 8


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def run_real_module():
    spec = importlib.util.spec_from_file_location("run_real", ROOT / "scripts/realdata/run_real.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------------------------------------
def stage1(bundle, man):
    """PCA-8, CCA-8 (CPF) and the full dictionary for every analysis row, as scripts/realdata/run_real.py builds them."""
    rr = run_real_module()
    rcfg = RepConfig(d=D, inputs="raw")
    rcfg = replace(rcfg, base=replace(rcfg.base, epochs=20, device="cpu"), head=replace(rcfg.head, device="cpu"))
    rcfg = replace(rcfg, raw=replace(rcfg.raw, **{k: tuple(v) if isinstance(v, list) else v
                                                  for k, v in man["raw_input"].items()}))
    reps, info = build_representations({"pca", "cca", "dict"},
                                       {"Z": bundle["pool_Z"], "W": bundle["pool_W"], "X": bundle["pool_X"]},
                                       {"all": (bundle["ana_Z"], bundle["ana_W"])}, rcfg,
                                       z_kind=man["z_kind"], w_kind=man["w_kind"], z_meta=man["z_meta"] or None,
                                       w_meta=man["w_meta"] or None, seed=SEED, log=log,
                                       extra_raw=rr.raw_extras(bundle, man, "raw"))
    return {r: v["all"] for r, v in reps.items() if r != "_base"}, info


def ecg_labels(cohort):
    rl = pd.read_csv(ECG_ROOT / "record_list.csv", parse_dates=["ecg_time"])
    chosen = choose_one(match_records(cohort, rl, ECG_WINDOWS["primary"]))
    mm = pd.read_csv(ECG_ROOT / "machine_measurements.csv",
                     usecols=["subject_id", "study_id", "cart_id", "bandwidth", "filtering", "rr_interval", "p_onset",
                              "p_end", "qrs_onset", "qrs_end", "t_end", "p_axis", "qrs_axis", "t_axis"])
    e = chosen.merge(mm, left_on=["person_id", "study_id"], right_on=["subject_id", "study_id"], how="left")
    e = e.set_index("person_id")
    phys = pd.DataFrame(index=e.index)
    for c in ("rr_interval", "p_onset", "p_end", "qrs_onset", "qrs_end", "t_end", "p_axis", "qrs_axis", "t_axis"):
        v = pd.to_numeric(e[c], errors="coerce").where(lambda s: s.abs() < 5000)
        phys[c + "_missing"] = v.isna().astype(float)
        phys[c] = v.fillna(v.median())
    phys["qrs_dur"] = (phys["qrs_end"] - phys["qrs_onset"]).clip(0, 400)
    style = pd.DataFrame(index=e.index)
    for c, min_n in (("cart_id", 30), ("bandwidth", 30), ("filtering", 30)):
        s = e[c].astype(str)
        top = s.value_counts()
        for v in top[top >= min_n].index:
            style[f"{c}={v}"] = (s == v).astype(float)
    return phys, style, {"n_carts_kept": int(sum(k.startswith("cart_id=") for k in style)),
                         "n_bandwidth": int(sum(k.startswith("bandwidth=") for k in style)),
                         "n_filtering": int(sum(k.startswith("filtering=") for k in style))}


def note_labels(cohort, top_exams: int = 15):
    """Composition of the documentation in the paper's note window: counts, lengths, exam types (no text kept)."""
    w = NOTE_WINDOWS["primary"]
    c = cohort[["person_id", "index_hadm_id", "index_admittime"]].copy()
    c["index_admittime"] = pd.to_datetime(c["index_admittime"])
    adm, idx = dict(zip(c.person_id, c.index_admittime)), dict(zip(c.person_id, c.index_hadm_id))
    rows = []
    for fname, kind in (("discharge.csv.gz", "DS"), ("radiology.csv.gz", "RR")):
        for ch in pd.read_csv(NOTE_ROOT / fname, chunksize=200_000,
                              usecols=["note_id", "subject_id", "hadm_id", "charttime", "text"], parse_dates=["charttime"]):
            ch = ch[ch.subject_id.isin(adm)]
            if ch.empty:
                continue
            dh = (ch.charttime - ch.subject_id.map(adm)).dt.total_seconds() / 3600
            if kind == "DS":
                keep = (dh >= -w.before_h) & (dh < 0) & (ch.hadm_id != ch.subject_id.map(idx))
            else:
                keep = (dh >= -w.before_h) & (dh <= w.after_h_radiology)
            k = ch[keep]
            rows.append(pd.DataFrame({"note_id": k.note_id, "person_id": k.subject_id, "kind": kind,
                                      "chars": k.text.str.len()}))
    notes = pd.concat(rows, ignore_index=True)
    det = pd.read_csv(NOTE_ROOT / "radiology_detail.csv.gz", usecols=["note_id", "field_name", "field_value"])
    det = det[(det.field_name == "exam_name") & det.note_id.isin(set(notes.note_id))]
    notes = notes.merge(det[["note_id", "field_value"]].rename(columns={"field_value": "exam"}), on="note_id", how="left")
    g = notes.groupby("person_id")
    style = pd.DataFrame({"n_rr": g.apply(lambda d: (d.kind == "RR").sum()),
                          "n_ds": g.apply(lambda d: (d.kind == "DS").sum()),
                          "log_chars": np.log1p(g.chars.sum())})
    style["log_n_rr"] = np.log1p(style.n_rr)
    exams = notes.loc[notes.kind == "RR", "exam"].fillna("unknown").value_counts().head(top_exams).index
    for ex in exams:
        cnt = notes[(notes.kind == "RR") & (notes.exam == ex)].groupby("person_id").size()
        style[f"exam={ex}"] = (cnt.reindex(style.index).fillna(0) / style.n_rr.clip(lower=1))
    return style.drop(columns=["n_rr", "n_ds"]).assign(has_ds=(style.n_ds > 0).astype(float)), {"n_notes": int(len(notes)),
                                                                                                "exam_types_kept": int(len(exams))}


# ---------------------------------------------------------------------------------------------------------------------
def cv_r2(F, Y, alpha=1.0, k=5, seed=0):
    """5-fold CV R^2 of ridge regressions of every column of Y on F (both standardized); per column."""
    n = len(Y)
    idx = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(idx, k)
    sse = np.zeros(Y.shape[1])
    for f in folds:
        tr = np.setdiff1d(idx, f)
        mf, sf = F[tr].mean(0), F[tr].std(0) + 1e-9
        my = Y[tr].mean(0)
        A = (F[tr] - mf) / sf
        B = np.linalg.solve(A.T @ A + alpha * len(tr) * 1e-3 * np.eye(A.shape[1]), A.T @ (Y[tr] - my))
        pred = ((F[f] - mf) / sf) @ B + my
        sse += ((Y[f] - pred) ** 2).sum(0)
    sst = ((Y - Y.mean(0)) ** 2).sum(0)
    return 1 - sse / np.maximum(sst, 1e-12)


def explain(P, content, style, weights=None, X=None):
    """Per-direction CV R^2 by content, by style, and the partial R^2 of style beyond content; plus weighted means.
    With X: everything is measured BEYOND X (gains over the X-only fit), because CPF's directions are X-conditional by
    construction and X is adjusted for in every analysis anyway -- what matters is the information beyond X."""
    if X is None:
        rc, rs, rcs = cv_r2(content, P), cv_r2(style, P), cv_r2(np.column_stack([content, style]), P)
        base = 0.0
    else:
        base = cv_r2(X, P)
        rc = cv_r2(np.column_stack([X, content]), P) - base
        rs = cv_r2(np.column_stack([X, style]), P) - base
        rcs = cv_r2(np.column_stack([X, content, style]), P) - base
    part = rcs - rc
    w = np.ones(P.shape[1]) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    out = {"content": rc.round(4).tolist(), "style": rs.round(4).tolist(), "style_beyond_content": part.round(4).tolist(),
           "mean_content": float(w @ rc), "mean_style": float(w @ rs), "mean_style_beyond_content": float(w @ part)}
    if X is not None:
        out["mean_X"] = float(w @ base)
    return out


def main() -> int:
    t0 = time.time()
    bundle, man = load_bundle("mimic_af")
    ids = np.asarray(bundle["ana_ids"])
    cohort = pd.read_csv(COHORT)
    cohort = cohort[cohort.person_id.isin(set(ids))].drop_duplicates("person_id")
    log(f"analysis rows {len(ids)}, cohort rows matched {len(cohort)}")
    phys, ecg_style, ecg_info = ecg_labels(cohort)
    log(f"ECG labels: {ecg_info}; ECG rows with a cart id {int(ecg_style.sum(1).gt(0).sum())}")
    note_style, note_info = note_labels(cohort)
    log(f"note labels: {note_info}")
    X = np.asarray(bundle["ana_X"], float)
    labs = np.asarray(bundle["ana_Wtab__t1"], float)
    content = np.column_stack([X, labs])
    al = lambda df: df.reindex(ids).fillna(0.0).to_numpy(float)          # noqa: E731  (rows without a label -> 0)
    S_ecg, S_note, PH = al(ecg_style), al(note_style), al(phys)
    cache = ROOT / "results/realdata/mimic_style_reps.npz"
    if cache.exists():                     # cache of the proxies (derived row-level data: results/ is ignored by git)
        z = np.load(cache)
        reps = {r: (z[f"{r}__z"], z[f"{r}__w"]) for r in ("pca", "cca", "dict")}
        info = json.loads(z["info"].item())
    else:
        log("stage 1 (as the paper run) ...")
        reps, info = stage1(bundle, man)
        np.savez(cache, info=json.dumps(info, default=float), **{f"{r}__{k}": reps[r][i] for r in ("pca", "cca", "dict")
                                                                 for i, k in ((0, "z"), (1, "w"))})
    log(f"stage 1 done: {sorted(reps)}; dictionary {info.get('dictionary', {}).get('dims')}")
    res = {"n": int(len(ids)), "ecg_labels": ecg_info, "note_labels": note_info, "dictionary": info.get("dictionary")}
    for side, S, C, Cx in (("notes", S_note, content, labs), ("ecg", S_ecg, np.column_stack([content, PH]),
                                                                  np.column_stack([labs, PH]))):
        j = 0 if side == "notes" else 1
        for rep in ("pca", "cca"):
            Pm = np.asarray(reps[rep][j], float)
            wts = Pm.var(0) if rep == "pca" else None                    # PCA: weight by the variance each direction carries
            res[f"{side}_{rep}"] = explain(Pm, C, S, wts)
            res[f"{side}_{rep}_beyondX"] = explain(Pm, Cx, S, wts, X=X)
        Dm = np.asarray(reps["dict"][j], float)
        Dm = (Dm - Dm.mean(0)) / (Dm.std(0) + 1e-9)
        keep = Dm.std(0) > 0.5
        res[f"{side}_dictionary"] = {k: v for k, v in explain(Dm[:, keep], C, S).items() if k.startswith("mean")}
        res[f"{side}_dictionary"]["n_columns"] = int(keep.sum())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))
    print("\n== share of each proxy set explained (5-fold CV R^2; PCA weighted by the variance of its directions)")
    print(f"{'':22s} {'content':>9s} {'style':>9s} {'style|content':>14s}")
    for side in ("notes", "ecg"):
        for rep in ("pca", "cca", "dictionary"):
            r = res[f"{side}_{rep}"]
            print(f"{side + ' ' + {'pca': 'PCA-8', 'cca': 'CPF (CCA-8)', 'dictionary': 'whole dictionary'}[rep]:22s} "
                  f"{r['mean_content']:9.3f} {r['mean_style']:9.3f} {r['mean_style_beyond_content']:14.3f}")
    print("\n== beyond X (gain over the X-only fit; content = labs, and ECG physiology for the ECG)")
    print(f"{'':22s} {'X only':>9s} {'content':>9s} {'style':>9s} {'style|content':>14s}")
    for side in ("notes", "ecg"):
        for rep in ("pca", "cca"):
            r = res[f"{side}_{rep}_beyondX"]
            print(f"{side + ' ' + {'pca': 'PCA-8', 'cca': 'CPF (CCA-8)'}[rep]:22s} {r['mean_X']:9.3f} {r['mean_content']:9.3f} "
                  f"{r['mean_style']:9.3f} {r['mean_style_beyond_content']:14.3f}")
    for side in ("notes", "ecg"):
        for rep in ("pca", "cca"):
            r = res[f"{side}_{rep}_beyondX"]
            print(f"  {side} {rep} per direction (beyond X): content {r['content']}\n  {'':10s} style|content {r['style_beyond_content']}")
    log(f"wrote {OUT} ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
