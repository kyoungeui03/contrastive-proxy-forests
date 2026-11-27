"""MIMIC-IV benchmark bundle (declared before any outcome was looked at).

Question with a known randomized answer: in patients discharged after their first atrial-fibrillation admission,
warfarin at discharge vs no anticoagulation -> all-cause death within one year (PRIMARY) and ischemic stroke
(SECONDARY).  Cochrane review of the placebo-controlled trials (Aguilar & Hart 2005, PMID 16034869; primary
prevention): death OR 0.69 (0.50-0.94), ischemic stroke OR 0.34 (0.23-0.52).

Modalities (roles fixed before the run):
  Z (treatment side) = clinical notes in the window before the treatment decision (cpf.mimic.notes, window
      `primary`: radiology reports in [admission - 30 d, admission + 6 h] + discharge summaries of earlier
      admissions in the 30 d before; ECG-transcription and treatment sentences are dropped before encoding).
      Base embedding = Bio_ClinicalBERT (frozen, mean-pooled over 512-token chunks); raw part = TF-IDF over the
      RAW_K most frequent POOL terms.
  W (outcome side) = the 12-lead ECG in [admission - 7 d, admission + 6 h] (cpf.mimic.ecg, window `primary`),
      clipped to +-5 mV and decimated 500 -> 100 Hz (anti-aliased), shape (12, 1000).  Raw part = per-lead
      log-magnitude spectrum, bins of 0.1 Hz (pad 1); the label-free selection chooses the bandwidth among 5-40 Hz.
Complete case: every analysed and pool row has both modalities.

Amendment 1 (before any run), the NHANES design carried over: hand-picked tabular controls t1..t5 (TAB_VERSIONS), and
an endpoint `infection` (principal-diagnosis infection admission) and every candidate control in ana_Ctab, which the
paper does not use.

Stage-1 pool (label-free, subject-disjoint from the analysed rows):
  (1) the first AF admission of every subject the cohort EXCLUDES (prior warfarin or a DOAC during it), with both
      modalities in the same windows (cohort_af_warfarin --population pool);
  (2) topped up with a seeded random share of the complete-case cohort until the pool holds POOL_TARGET rows, at most
      POOL_MAX_FRAC of the cohort.  The share is decided from modality availability counts only (no A, no outcome).
Nothing about A, time or event enters Stage 1 (Theorem 2).

The build reads credentialed data and prints AGGREGATES ONLY.  The bundle holds derived row-level features (embeddings,
TF-IDF weights, down-sampled ECGs, X, A, outcome): it is covered by the PhysioNet data use agreement and stays with
the credentialed user.

  python scripts/realdata/prepare.py mimic_af        # -> $CPF_REALDATA/bundles/mimic_af.npz (+ .json)
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from cpf.paths import mimic_ecg_root, results_root

from .common import save_bundle

TEXT_MODEL = "emilyalsentzer/Bio_ClinicalBERT"
RAW_K = 2000                          # TF-IDF columns of the raw text block
ECG_FS_OUT = 100                      # Hz after decimation (factor 5)
ECG_CLIP_MV = 5.0
# raw-input dictionary for this bundle (cpf.encoders.dictionary.RawInputConfig overrides, read by run_real.py):
# pad 1 on 1,000 samples at 100 Hz = 0.1 Hz per bin, so bands 50..400 = 5..40 Hz (QRS energy sits at 5-15 Hz)
RAW_INPUT = {"bands": [50, 100, 200, 300, 400], "pad": 1}
POOL_TARGET = 6000
POOL_MAX_FRAC = 0.35
SEED = 20261029
# Conventional NC-CSF with hand-picked tabular controls (amendment 1, as the NHANES t1..t4): blocks of the cohort's
# candidate columns, then every Z block x W block.  t1 = all candidates on each side (the NC-CSF paper's construction,
# declared first; prediction M4 uses it).  Measured flags travel with their lab.
TAB_BLOCKS = {
    "Z_access": ["language_english", "insurance_private"],                      # who reaches anticoagulation care
    "Z_process": ["admit_dow_weekend", "index_year_centered"],                   # when / in which era the decision fell
    "W_heme": ["platelet_baseline", "platelet_baseline_measured", "albumin_baseline", "albumin_baseline_measured"],
    "W_liver": ["alt_baseline_log", "alt_baseline_measured", "ast_baseline_log", "ast_baseline_measured"],
}
TAB_VERSIONS = {
    "t1": (["Z_access", "Z_process"], ["W_heme", "W_liver"], "every candidate on its side (the NC-CSF paper's construction)"),
    "t2": (["Z_access"], ["W_heme"], "access to care (Z) x platelets and albumin (W)"),
    "t3": (["Z_access"], ["W_liver"], "access to care (Z) x liver enzymes (W)"),
    "t4": (["Z_process"], ["W_heme"], "admission day and era (Z) x platelets and albumin (W)"),
    "t5": (["Z_process"], ["W_liver"], "admission day and era (Z) x liver enzymes (W)"),
}
# Proxy-Rank (--tab-version auto) chooses Z and W among these values; the measured flags are left out (each lab
# value already holds its default when unmeasured)
TAB_CANDIDATES = ["language_english", "insurance_private", "admit_dow_weekend", "index_year_centered",
                  "platelet_baseline", "albumin_baseline", "alt_baseline_log", "ast_baseline_log"]

# Cochrane review of the placebo-controlled trials (Aguilar MI, Hart R. Cochrane Database Syst Rev 2005;
# PMID 16034869), adjusted-dose warfarin vs placebo/control, primary prevention; abstract figures.
TRIAL = {"death": {"or": 0.69, "lo": 0.50, "hi": 0.94,
                   "source": "Aguilar & Hart 2005 (Cochrane, PMID 16034869): all-cause death OR 0.69 (95% CI 0.50-0.94), "
                             "adjusted-dose warfarin vs placebo, non-valvular AF, primary prevention"},
         "stroke": {"or": 0.34, "lo": 0.23, "hi": 0.52,
                    "source": "Aguilar & Hart 2005 (Cochrane, PMID 16034869): ischemic stroke OR 0.34 (95% CI 0.23-0.52)"}}


def log(m):
    print(m, flush=True)


# ---------------------------------------------------------------------------
# the trial benchmark on this cohort's scale
# ---------------------------------------------------------------------------
def km_curve(time, event, grid):
    """Kaplan-Meier survival evaluated on `grid` (right-continuous)."""
    t, e = np.asarray(time, float), np.asarray(event, int)
    ut = np.unique(t[e == 1])
    s, cur, out = 1.0, 0, np.ones(len(grid))
    surv_at = {}
    for u in ut:
        at_risk = (t >= u).sum()
        d = ((t == u) & (e == 1)).sum()
        s *= 1.0 - d / at_risk
        surv_at[u] = s
    keys = np.array(sorted(surv_at))
    vals = np.array([surv_at[k] for k in keys])
    for i, g in enumerate(grid):
        j = np.searchsorted(keys, g, side="right") - 1
        out[i] = 1.0 if j < 0 else vals[j]
    return out


def trial_benchmark(time, event, A, h: float, endpoint: str, trial: dict | None = None) -> dict:
    """Translate the trial odds ratio to this cohort: with the odds ratio read as a hazard ratio theta (annual death
    risk ~5% in the trials, so OR ~ RR ~ HR) and proportional hazards, S1(t) = S0(t)^theta.  Baseline S0 = the
    Kaplan-Meier curve of the WHOLE analysis cohort (as the NHANES statin benchmark); the untreated arm's curve is
    reported as a sensitivity.  Returns the implied ATE on both scales for theta = point, CI ends."""
    grid = np.linspace(0, h, 721)
    tr = trial if trial is not None else TRIAL[endpoint]       # another track passes its own trial entry
    out = {"source": tr["source"], "horizon": float(h), "assumption": "OR read as a proportional hazard ratio; "
           "S1 = S0^theta applied to the cohort's Kaplan-Meier curve", "expected": tr.get("expected", "benefit (tau > 0)")}
    for base, mask in (("cohort_km", np.ones(len(A), bool)), ("untreated_km", np.asarray(A) == 0)):
        S0 = km_curve(np.asarray(time)[mask], np.asarray(event)[mask], grid)
        res = {}
        for k in ("or", "lo", "hi"):
            th = tr[k]
            res[k] = {"survival.probability": float(S0[-1] ** th - S0[-1]),
                      "RMST": float(np.trapezoid(S0 ** th - S0, grid))}
        # a larger theta = a smaller benefit: the interval runs from theta = hi (small) to theta = lo (large)
        out[base] = {"S0_at_h": float(S0[-1]), "point": {t: res["or"][t] for t in res["or"]},
                     "range": {t: [res["hi"][t], res["lo"][t]] for t in res["or"]}}
    out["survival.probability"] = out["cohort_km"]["range"]["survival.probability"]
    out["RMST"] = out["cohort_km"]["range"]["RMST"]
    return out


def null_benchmark(time, event, A, h: float, source: str) -> dict:
    """A negative-control outcome: the known answer is no effect on either scale.  Same layout as trial_benchmark, so the
    report reads both the same way; `kind` = "null" switches the verdicts to the negative-control rules."""
    grid = np.linspace(0, h, 721)
    zero = {"survival.probability": 0.0, "RMST": 0.0}
    out = {"kind": "null", "source": source, "horizon": float(h), "expected": "no effect (tau = 0)",
           "assumption": "no pharmacological path from warfarin to the outcome; the path through prevented strokes "
                         "(post-stroke infection) is small"}
    for base, mask in (("cohort_km", np.ones(len(A), bool)), ("untreated_km", np.asarray(A) == 0)):
        S0 = km_curve(np.asarray(time)[mask], np.asarray(event)[mask], grid)
        out[base] = {"S0_at_h": float(S0[-1]), "point": dict(zero), "range": {t: [0.0, 0.0] for t in zero}}
    out["survival.probability"] = [0.0, 0.0]
    out["RMST"] = [0.0, 0.0]
    return out


# ---------------------------------------------------------------------------
# modalities
# ---------------------------------------------------------------------------
def _ecg_root() -> Path:
    return mimic_ecg_root()


def ecg_availability(frame: pd.DataFrame) -> pd.DataFrame:
    """Primary-window chosen ECG per subject and whether both WFDB files are on disk (no signal is read)."""
    from cpf.mimic.ecg import WINDOWS, choose_one, load_record_list, match_records
    root = _ecg_root()
    one = choose_one(match_records(frame, load_record_list(root), WINDOWS["primary"]))
    one["on_disk"] = one["path"].map(lambda p: (root / f"{p}.hea").exists() and (root / f"{p}.dat").exists())
    return one


def ecg_tensor(frame: pd.DataFrame, cache_tag: str):
    """(n, 12, 1000) float16, available (n,) -- clipped to +-ECG_CLIP_MV and decimated to ECG_FS_OUT Hz."""
    from scipy.signal import decimate

    from cpf.mimic.ecg import build_ecg_tensor
    cache = results_root() / "mimic" / "modality_cache" / f"ecg_{cache_tag}_primary.npz"
    raw, avail, _ = build_ecg_tensor(frame, _ecg_root(), "primary", cache=cache)
    q = 500 // ECG_FS_OUT
    out = np.zeros((len(raw), raw.shape[1], raw.shape[2] // q), np.float16)
    for s in range(0, len(raw), 256):
        blk = np.clip(raw[s:s + 256].astype(np.float32), -ECG_CLIP_MV, ECG_CLIP_MV)
        out[s:s + 256] = decimate(blk, q, axis=-1, zero_phase=True).astype(np.float16)
    return out, avail


def notes(frame: pd.DataFrame, treatment: str = "anticoagulation"):
    from cpf.mimic.notes import TREATMENT_VOCAB, collect_notes, filter_report, note_root
    texts, counts = collect_notes(frame, note_root(), "primary", treatment=TREATMENT_VOCAB[treatment])
    avail = np.array([bool(t.strip()) for t in texts])
    return texts, avail, filter_report(counts, len(frame))


def _tag(ids) -> str:
    return hashlib.md5(np.asarray(ids, np.int64).tobytes()).hexdigest()[:10]


# ---------------------------------------------------------------------------
def build(name: str = "mimic_af", *, device: str = "auto", limit: int | None = None) -> Path:
    """limit (smoke only): a seeded subsample of `limit` cohort and limit // 2 pool subjects."""
    from cpf.mimic.cohort_af_warfarin import X_COLS
    from cpf.mimic.notes import encode_texts

    from .common import text_tfidf_raw
    cdir = results_root() / "mimic" / "cohorts"
    coh = pd.read_csv(cdir / "mimic_af_warfarin_death.csv")
    pool0 = pd.read_csv(cdir / "mimic_af_warfarin_death_pool.csv")
    if limit:
        coh = coh.sample(n=min(limit, len(coh)), random_state=1).sort_values("person_id").reset_index(drop=True)
        pool0 = pool0.sample(n=min(limit // 2, len(pool0)), random_state=1).sort_values("person_id").reset_index(drop=True)
    cman = json.loads((cdir / "mimic_af_warfarin_death.manifest.json").read_text())
    if set(coh["person_id"]) & set(pool0["person_id"]):
        raise RuntimeError("cohort and pool share subjects")
    both = pd.concat([coh.assign(_src="cohort"), pool0.assign(_src="pool")], ignore_index=True)

    # 1) availability of both modalities (counts only)
    ecg_one = ecg_availability(both)
    has_ecg = both["person_id"].isin(ecg_one.loc[ecg_one["on_disk"], "person_id"]).to_numpy()
    missing_files = int((~ecg_one["on_disk"]).sum())
    texts, has_note, frep = notes(both)
    cc = has_ecg & has_note
    log(f"complete case: cohort {int(cc[both._src.eq('cohort')].sum())}/{int(both._src.eq('cohort').sum())}, "
        f"pool {int(cc[both._src.eq('pool')].sum())}/{int(both._src.eq('pool').sum())}; "
        f"ECG files still missing on disk: {missing_files}")
    if missing_files:
        log("  WARNING: rows whose chosen ECG is not downloaded yet are treated as missing; finish the fetch first "
            "(scripts/data/fetch_physionet.py records ...) or the pool / cohort will be smaller than planned")

    # 2) the pool: excluded-AF subjects with both modalities + a label-free random top-up from the cohort
    ccoh = np.flatnonzero(cc & both._src.eq("cohort").to_numpy())
    cpool = np.flatnonzero(cc & both._src.eq("pool").to_numpy())
    k = int(min(max(POOL_TARGET - len(cpool), 0), round(POOL_MAX_FRAC * len(ccoh))))
    rng = np.random.default_rng([SEED, 7])
    moved = np.sort(rng.choice(ccoh, size=k, replace=False)) if k else np.array([], int)
    pool_idx = np.sort(np.concatenate([cpool, moved]))
    ana_idx = np.setdiff1d(ccoh, moved)
    log(f"pool = {len(cpool)} excluded-AF + {k} moved from the cohort = {len(pool_idx)}; analysed = {len(ana_idx)}")

    # 3) Z: Bio_ClinicalBERT embedding + TF-IDF over the pool's most frequent terms
    order = np.concatenate([pool_idx, ana_idx])
    tx = [texts[i] for i in order]
    emb, _ = encode_texts(tx, TEXT_MODEL, device=device,
                          cache=results_root() / "mimic" / "modality_cache" / f"notes_bert_{_tag(both.person_id.to_numpy()[order])}.npz")
    zraw = text_tfidf_raw(tx[:len(pool_idx)], tx, k=RAW_K)

    # 4) W: the ECG tensor of exactly these rows
    W, w_ok = ecg_tensor(both.iloc[order][["person_id", "index_admittime"]].reset_index(drop=True),
                         _tag(both.person_id.to_numpy()[order]))
    if not w_ok.all():
        raise RuntimeError(f"{int((~w_ok).sum())} chosen ECG records unreadable although on disk")

    npool = len(pool_idx)
    P, Aa = both.iloc[pool_idx].reset_index(drop=True), both.iloc[ana_idx].reset_index(drop=True)
    x = lambda f: f[X_COLS].to_numpy(np.float32)                                                   # noqa: E731
    arrays = {"pool_Z": emb[:npool].astype(np.float32), "ana_Z": emb[npool:].astype(np.float32),
              "pool_Zraw": zraw[:npool], "ana_Zraw": zraw[npool:],
              "pool_W": W[:npool], "ana_W": W[npool:], "pool_X": x(P), "ana_X": x(Aa),
              "ana_A": Aa["A"].to_numpy(np.int8), "ana_time": Aa["time"].to_numpy(np.float32),
              "ana_event": Aa["event"].to_numpy(np.int8),
              "ana_time__stroke": Aa["time_stroke"].to_numpy(np.float32),
              "ana_event__stroke": Aa["event_stroke"].to_numpy(np.int8),
              "ana_time__infection": Aa["time_infection"].to_numpy(np.float32),
              "ana_event__infection": Aa["event_infection"].to_numpy(np.int8),
              "ana_ids": Aa["person_id"].to_numpy(np.int64), "pool_ids": P["person_id"].to_numpy(np.int64)}
    # hand-picked controls: the raw columns, each z-scored on the analysed rows (as the NHANES candidates)
    zs = lambda c: ((Aa[c] - Aa[c].mean()) / (Aa[c].std() + 1e-9)).to_numpy(np.float32)                # noqa: E731
    tab_versions = {}
    for v, (zb, wb, why) in TAB_VERSIONS.items():
        zc, wc = [c for b in zb for c in TAB_BLOCKS[b]], [c for b in wb for c in TAB_BLOCKS[b]]
        arrays[f"ana_Ztab__{v}"] = np.column_stack([zs(c) for c in zc])
        arrays[f"ana_Wtab__{v}"] = np.column_stack([zs(c) for c in wc])
        tab_versions[v] = {"z_cols": zc, "w_cols": wc, "rationale": why}
    arrays["ana_Ctab"] = np.column_stack([zs(c) for c in TAB_CANDIDATES])
    h, h_s, h_i = float(cman["horizon_days"]), float(cman["horizon_days_stroke"]), float(cman["horizon_days_infection"])
    T, E, A = arrays["ana_time"], arrays["ana_event"], arrays["ana_A"]
    man = {"kind": "benchmark", "exposure": "warfarin", "time_unit": "days", "z_kind": "tabular", "w_kind": "waveform",
           "z_meta": {}, "w_meta": {}, "x_cols": list(X_COLS), "horizon_default": h,
           # antiplatelet AT DISCHARGE is decided together with A (aspirin is the usual substitute for warfarin), so it
           # is not a pre-treatment covariate: excluded from the main X, added back in the sensitivity X (XVAR=sens)
           "x_sensitivity_add": ["antiplatelet_at_index"],
           "raw_input": RAW_INPUT,
           "benchmark": trial_benchmark(T, E, A, h, "death"),
           "endpoints": {"stroke": {"horizon_default": h_s, "description": cman["secondary_outcome"],
                                    "benchmark": trial_benchmark(arrays["ana_time__stroke"], arrays["ana_event__stroke"],
                                                                 A, h_s, "stroke")},
                         "infection": {"horizon_default": h_i, "description": cman["negative_control_outcome"],
                                       "benchmark": null_benchmark(arrays["ana_time__infection"], arrays["ana_event__infection"],
                                                                   A, h_i, "negative-control outcome ("
                                                                   "amendment 1): " + cman["negative_control_outcome"])}},
           "tab_versions": tab_versions, "tab_candidates": list(TAB_CANDIDATES),
           "cohort": {k: v for k, v in cman.items() if k not in ("x_cols", "z_cols", "w_cols")},
           "design": {"seed": SEED, "pool_target": POOL_TARGET, "pool_max_frac": POOL_MAX_FRAC,
                      "pool_excluded_af": int(len(cpool)), "pool_moved_from_cohort": int(k),
                      "text_model": TEXT_MODEL, "raw_k": RAW_K, "ecg_fs": ECG_FS_OUT, "ecg_clip_mv": ECG_CLIP_MV,
                      "note_window": "primary", "ecg_window": "primary", "missing": "complete case"},
           "counts": {"n_analysed": int(len(ana_idx)), "n_pool": int(npool), "n_treated": int(A.sum()),
                      "deaths": int(E.sum()), "death_rate": float(E.mean()), "strokes": int(arrays["ana_event__stroke"].sum()),
                      "infection_admissions": int(arrays["ana_event__infection"].sum()),
                      "cohort_complete_case": int(len(ccoh)), "cohort_total": int(both._src.eq("cohort").sum()),
                      "treated_share_complete_case": float(A.mean()),
                      "treated_share_cohort_total": float(coh["A"].mean()),
                      "ecg_files_missing_at_build": missing_files},
           "note_filter": frep}
    p = save_bundle(name, arrays, man)
    log(json.dumps({"bundle": str(p), **man["counts"], "pool": man["design"]["pool_excluded_af"]}, indent=2))
    return p
