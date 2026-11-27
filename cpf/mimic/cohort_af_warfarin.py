#!/usr/bin/env python3
"""AF + warfarin -> ischemic stroke cohort from MIMIC-IV (hosp), over the derived tables of cpf.mimic.derived.

Pre-registered rules:
  population  : adults with an atrial-fibrillation diagnosis on the INDEX admission
                (first AF-flagged admission), discharged alive, no warfarin before that
                admission (new user), no DOAC during it (the contrast is warfarin vs NO
                anticoagulation, Hart 2007).
  index       : discharge time of the index admission.
  A           : warfarin ACTIVE AT INDEX  == pre_index_sameday  (start <= index AND
                coalesce(stop, start) >= index - 1 day).
  outcome     : first LATER admission carrying an ischemic-stroke diagnosis
                (ICD-10 I63*, I64 ; ICD-9 433.x1, 434.x1, 436) from the raw diagnoses_icd;
                falls back to the derived dx_stroke flag (which may include haemorrhagic
                stroke -- flagged in the manifest) when the raw file is absent.
  follow-up   : from index; death (dod) CENSORS (net risk); last contact + 30 d
                censors; capped at `cap_days`.  Events within the first 7 d are excluded
                (treatment-emergent window).
  horizon     : h = 2/3 cap so survprob sits strictly inside follow-up.
  X           : CHA2DS2-VASc / HAS-BLED style baseline covariates + utilisation.
  tabular Z   : health-system variables (language, insurance, weekend, index year).
  tabular W   : pre-index labs with no causal path to stroke (platelet, albumin, ALT, AST)
                + measured flags.  INR is EXCLUDED from W (it is warfarin's pharmacodynamic
                read-out, i.e. downstream of A).

Track `af_death` (the real-data benchmark of the paper):
  same population and A, minus patients discharged to HOSPICE (raw admissions.discharge_location;
  no anticoagulation indication, life expectancy of days -- the standard comparative-effectiveness
  exclusion).  PRIMARY outcome = all-cause death within `cap_days` of the index discharge
  (columns time / event): MIMIC-IV `dod` holds hospital AND state death records and is complete up
  to one year after the last hospital discharge, so nobody is censored before cap_days.  The stroke
  endpoint above is kept as a SECONDARY outcome (time_stroke / event_stroke, death censors).  NEGATIVE-CONTROL
  outcome (amendment 1): a later admission whose principal diagnosis is an infection (INFECT10 / INFECT9;
  time_infection / event_infection, same follow-up rules as stroke) -- frailty drives it, warfarin does not.
Population `pool` (Stage-1 pool, label-free): the first AF admission (adult, discharged alive, not
  to hospice) of every subject who is NOT eligible for the cohort because of prior warfarin or a DOAC
  during that admission.  Subject-disjoint from the cohort by construction; the same X columns are
  computed; A / time / event are dropped (Stage 1 never sees them).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cpf.paths import resolve_mimic_derived, resolve_mimic_raw, results_root   # noqa: E402

WARFARIN = "warfarin|coumadin|jantoven"
DOAC = "apixaban|eliquis|rivaroxaban|xarelto|dabigatran|pradaxa|edoxaban|savaysa"
STROKE10 = "^(I63|I64)"
STROKE9 = "^(4330[1]|4331[1]|4332[1]|4333[1]|4338[1]|4339[1]|4340[1]|4341[1]|4349[1]|436)"
# negative-control outcome of track af_death (amendment 1; not used in the paper): a later admission whose PRINCIPAL
# diagnosis (seq_num = 1) is an infection warfarin has no pharmacological path to -- sepsis, pneumonia (aspiration
# pneumonia J69 / 507 left out: it follows stroke, which warfarin prevents), urinary tract infection, cellulitis
INFECT10 = "^(A40|A41|J12|J13|J14|J15|J16|J17|J18|N390|N10|N12|N300|N309|L03)"
INFECT9 = "^(038|480|481|482|483|484|485|486|5990|5901|5908|5909|5950|5959|681|682)"

X_COLS = ["age", "sex", "race_white", "hypertension", "diabetes", "heart_failure", "prior_stroke", "vascular",
          "renal", "liver", "prior_bleeding", "alcohol", "prior_mi", "prior_med_count_log", "prior_visit_count_log",
          "visit_emergency", "creatinine_baseline", "creatinine_baseline_measured", "hemoglobin_baseline",
          "hemoglobin_baseline_measured", "antiplatelet_at_index"]
Z_COLS = ["language_english", "insurance_private", "admit_dow_weekend", "index_year_centered"]
W_COLS = ["platelet_baseline", "platelet_baseline_measured", "albumin_baseline", "albumin_baseline_measured",
          "alt_baseline_log", "alt_baseline_measured", "ast_baseline_log", "ast_baseline_measured"]


TRACKS = ("stroke", "af_death")
POPULATIONS = ("cohort", "pool")
HOSPICE = "hospice"


def build(derived: Path, raw: Path | None, *, cap_days: int = 365, horizon_days: int | None = None,
          track: str = "stroke", population: str = "cohort") -> tuple[pd.DataFrame, dict]:
    import duckdb
    if track not in TRACKS or population not in POPULATIONS:
        raise ValueError(f"track in {TRACKS}, population in {POPULATIONS}")
    if (track != "stroke" or population != "cohort") and (raw is None or not (raw / "hosp" / "diagnoses_icd.csv.gz").exists()):
        raise FileNotFoundError("track af_death / the pool need the raw MIMIC-IV hosp files (diagnoses_icd, admissions)")
    D = str(derived)
    con = duckdb.connect()
    con.execute(f"SET threads TO 4")
    prior_warf = f"""EXISTS (SELECT 1 FROM read_parquet('{D}/target_meds.parquet') m
                        WHERE m.subject_id = f.subject_id AND regexp_matches(m.drug_lower, '{WARFARIN}') AND m.starttime < f.admittime)"""
    doac_idx = f"""EXISTS (SELECT 1 FROM read_parquet('{D}/target_meds.parquet') m
                        WHERE m.subject_id = f.subject_id AND m.hadm_id = f.hadm_id AND regexp_matches(m.drug_lower, '{DOAC}'))"""
    if population == "cohort":
        eligibility = f"""-- new user: no warfarin BEFORE the index admission
        AND NOT {prior_warf}
        -- no DOAC during the index admission (contrast = warfarin vs NO anticoagulation)
        AND NOT {doac_idx}"""
    else:                                          # the Stage-1 pool: exactly the AF patients the cohort excludes
        eligibility = f"AND ({prior_warf} OR {doac_idx})"
    if track == "af_death":
        adm_raw = raw / "hosp" / ("admissions.csv.gz" if (raw / "hosp" / "admissions.csv.gz").exists() else "admissions.csv")
        eligibility += f"""
        AND NOT EXISTS (SELECT 1 FROM read_csv_auto('{adm_raw}') r WHERE r.hadm_id = f.hadm_id
                        AND lower(coalesce(r.discharge_location, '')) LIKE '%{HOSPICE}%')"""
    # the 7-day stroke blanking window excludes subjects of the cohort only (the pool has no outcome)
    blanking = "TRUE" if population == "pool" else """NOT EXISTS (SELECT 1 FROM stroke st JOIN adm a ON a.subject_id = st.subject_id AND a.hadm_id = st.hadm_id
                        WHERE st.subject_id = s0_all.subject_id AND a.admittime > s0_all.idx AND a.admittime <= s0_all.idx + INTERVAL 7 DAY)"""
    death_cols = "" if track != "af_death" else f""",
      CASE WHEN s.dod IS NOT NULL AND date_diff('day', CAST(s.idx AS DATE), CAST(s.dod AS DATE)) <= {cap_days} THEN 1.0 ELSE 0.0 END AS event_death,
      CASE WHEN s.dod IS NOT NULL AND date_diff('day', CAST(s.idx AS DATE), CAST(s.dod AS DATE)) <= {cap_days}
           THEN CAST(date_diff('day', CAST(s.idx AS DATE), CAST(s.dod AS DATE)) AS DOUBLE) ELSE {float(cap_days)} END AS time_death_raw,
      CASE WHEN ie.et IS NOT NULL THEN 1.0 ELSE 0.0 END AS event_infection,
      least(coalesce(date_diff('day', s.idx, ie.et), {cap_days}),
            coalesce(date_diff('day', s.idx, CAST(s.dod AS TIMESTAMP)), {cap_days}),
            coalesce(date_diff('day', s.idx, ct.last_seen) + 30, {cap_days}), {cap_days}) AS time_infection_raw"""
    # same follow-up rules as the stroke endpoint: events in (index + 7 d, index + cap], death / last contact + 30 d censor
    nco_ctes = "" if track != "af_death" else f""",
    infect AS (SELECT DISTINCT d.subject_id, d.hadm_id FROM read_csv_auto('{raw / "hosp" / "diagnoses_icd.csv.gz"}') d
               WHERE d.seq_num = 1 AND ((d.icd_version = 10 AND regexp_matches(d.icd_code, '{INFECT10}'))
                                     OR (d.icd_version = 9  AND regexp_matches(d.icd_code, '{INFECT9}')))),
    infect_event AS (
      SELECT s0.subject_id, min(a.admittime) AS et
      FROM s0 JOIN infect i ON i.subject_id = s0.subject_id JOIN adm a ON a.subject_id = i.subject_id AND a.hadm_id = i.hadm_id
      WHERE a.admittime > s0.idx + INTERVAL 7 DAY AND a.admittime <= s0.idx + INTERVAL {cap_days} DAY
      GROUP BY 1
    )"""
    nco_join = "" if track != "af_death" else "\n    LEFT JOIN infect_event ie USING (subject_id)"
    if raw is not None and (raw / "hosp" / "diagnoses_icd.csv.gz").exists():
        stroke_src = f"""SELECT DISTINCT d.subject_id, d.hadm_id
                         FROM read_csv_auto('{raw / "hosp" / "diagnoses_icd.csv.gz"}') d
                         WHERE (d.icd_version = 10 AND regexp_matches(d.icd_code, '{STROKE10}'))
                            OR (d.icd_version = 9  AND regexp_matches(d.icd_code, '{STROKE9}'))"""
        stroke_def = "raw diagnoses_icd: ICD-10 I63*/I64, ICD-9 433.x1/434.x1/436 (ischemic)"
    else:
        stroke_src = f"SELECT DISTINCT subject_id, hadm_id FROM read_parquet('{D}/diagnosis_flags.parquet') WHERE dx_stroke = 1"
        stroke_def = "derived dx_stroke flag (MAY INCLUDE HAEMORRHAGIC STROKE -- re-run with raw diagnoses_icd)"
    DEF = dict(creatinine=1.0, hemoglobin=12.0, platelet=220.0, albumin=3.5, alt=25.0, ast=25.0)

    # Baseline labs are anchored BEFORE THE INDEX ADMISSION (admittime), not before discharge:
    # a value drawn during the index stay post-dates the warfarin order for ~88% of the treated
    # (measured), which would put W downstream of A (C2 violated).
    def lab(nm, log=False):
        v = f"""(SELECT l.valuenum FROM read_parquet('{D}/target_labs.parquet') l
                 WHERE l.subject_id = s.subject_id AND l.lab_name = '{nm}'
                   AND l.charttime < s.admittime AND l.charttime >= s.admittime - INTERVAL 365 DAY
                 ORDER BY l.charttime DESC LIMIT 1)"""
        return f"ln(1 + greatest(coalesce({v}, {DEF[nm]}), 0))" if log else f"coalesce({v}, {DEF[nm]})"

    def meas(nm):
        return f"""CASE WHEN EXISTS (SELECT 1 FROM read_parquet('{D}/target_labs.parquet') l
                   WHERE l.subject_id = s.subject_id AND l.lab_name = '{nm}' AND l.charttime < s.admittime
                     AND l.charttime >= s.admittime - INTERVAL 365 DAY) THEN 1.0 ELSE 0.0 END"""

    # pre_index_sameday at DATE granularity: start <= index AND stop-date >= index-date (MIMIC
    # stoptimes sit at 00:00 of the discharge date; a 1-day slack would admit orders stopped the
    # previous day).
    def drug_at_index(rx, name):
        return f"""CASE WHEN EXISTS (SELECT 1 FROM read_parquet('{D}/target_meds.parquet') m
            WHERE m.subject_id = s.subject_id AND m.hadm_id = s.hadm_id AND regexp_matches(m.drug_lower, '{rx}')
              AND m.starttime <= s.idx AND CAST(coalesce(m.stoptime, m.starttime) AS DATE) >= CAST(s.idx AS DATE)) THEN 1.0 ELSE 0.0 END AS {name}"""

    q = f"""
    WITH adm AS (SELECT * FROM read_parquet('{D}/core_admissions.parquet')),
    af_adm AS (
      SELECT a.subject_id, a.hadm_id, a.admittime, a.dischtime, a.deathtime, a.admission_type, a.insurance,
             a.language, a.race, a.gender, a.anchor_age, a.age, a.dod, a.hospital_expire_flag
      FROM adm a JOIN read_parquet('{D}/diagnosis_flags.parquet') f USING (subject_id, hadm_id)
      WHERE f.dx_afib = 1 AND a.dischtime IS NOT NULL
    ),
    first_af AS (
      SELECT * FROM (SELECT *, row_number() OVER (PARTITION BY subject_id ORDER BY admittime) AS rn FROM af_adm) WHERE rn = 1
    ),
    stroke AS ({stroke_src}),
    s0_all AS (
      SELECT f.subject_id, f.hadm_id, f.dischtime AS idx, f.admittime, f.dischtime, f.deathtime, f.admission_type,
             f.insurance, f.language, f.race, f.gender, f.anchor_age, coalesce(f.age, f.anchor_age) AS age_at_index, f.dod, f.hospital_expire_flag
      FROM first_af f
      WHERE coalesce(f.hospital_expire_flag, 0) = 0 AND f.deathtime IS NULL AND coalesce(f.age, f.anchor_age) >= 18
        {eligibility}
    ),
    -- treatment-emergent window: a stroke admission inside the 7-day
    -- blanking window EXCLUDES the subject rather than being silently dropped as a non-event
    s0 AS (
      SELECT s0_all.* FROM s0_all
      WHERE {blanking}
    ),
    -- prior stroke (any admission before index) is a CHA2DS2-VASc covariate; events are LATER admissions
    prior_stroke AS (SELECT DISTINCT st.subject_id FROM stroke st JOIN adm a USING (subject_id, hadm_id) JOIN s0 ON s0.subject_id = st.subject_id
                     WHERE a.admittime <= s0.idx),
    stroke_event AS (
      SELECT s0.subject_id, min(a.admittime) AS et
      FROM s0 JOIN stroke st ON st.subject_id = s0.subject_id JOIN adm a ON a.subject_id = st.subject_id AND a.hadm_id = st.hadm_id
      WHERE a.admittime > s0.idx + INTERVAL 7 DAY AND a.admittime <= s0.idx + INTERVAL {cap_days} DAY
      GROUP BY 1
    ),
    contact AS (SELECT subject_id, max(coalesce(dischtime, admittime)) AS last_seen FROM adm GROUP BY 1),
    flags_prior AS (
      SELECT s0.subject_id,
             max(f.dx_hypertension) AS hypertension, max(f.dx_diabetes) AS diabetes, max(f.dx_heart_failure) AS heart_failure,
             max(f.dx_vascular) AS vascular, max(f.dx_renal) AS renal, max(f.dx_liver) AS liver, max(f.dx_bleeding) AS prior_bleeding,
             max(f.dx_alcohol) AS alcohol, max(f.dx_mi) AS prior_mi
      FROM s0 JOIN read_parquet('{D}/diagnosis_flags.parquet') f ON f.subject_id = s0.subject_id
      JOIN adm a ON a.subject_id = f.subject_id AND a.hadm_id = f.hadm_id
      WHERE a.admittime <= s0.idx GROUP BY 1
    ),
    pmed AS (SELECT m.subject_id, count(DISTINCT m.drug_lower) AS n_med FROM read_parquet('{D}/target_meds.parquet') m JOIN s0 USING (subject_id)
             WHERE m.starttime < s0.admittime GROUP BY 1),
    pvis AS (SELECT a.subject_id, count(*) AS n_visit FROM adm a JOIN s0 USING (subject_id) WHERE a.admittime < s0.admittime GROUP BY 1){nco_ctes}
    SELECT
      s.subject_id AS person_id, CAST(s.idx AS DATE) AS index_date, s.hadm_id AS index_hadm_id, s.admittime AS index_admittime, s.idx AS index_ts,
      {drug_at_index(WARFARIN, 'A')},
      CASE WHEN ee.et IS NOT NULL THEN 1.0 ELSE 0.0 END AS event,
      least(coalesce(date_diff('day', s.idx, ee.et), {cap_days}),
            coalesce(date_diff('day', s.idx, CAST(s.dod AS TIMESTAMP)), {cap_days}),
            coalesce(date_diff('day', s.idx, ct.last_seen) + 30, {cap_days}), {cap_days}) AS time_raw,
      CAST(s.age_at_index AS DOUBLE) AS age,
      CASE WHEN lower(s.gender) = 'f' THEN 1.0 ELSE 0.0 END AS sex,
      CASE WHEN lower(coalesce(s.race, '')) LIKE '%white%' THEN 1.0 ELSE 0.0 END AS race_white,
      CAST(coalesce(g.hypertension, 0) AS DOUBLE) AS hypertension, CAST(coalesce(g.diabetes, 0) AS DOUBLE) AS diabetes,
      CAST(coalesce(g.heart_failure, 0) AS DOUBLE) AS heart_failure,
      CASE WHEN ps.subject_id IS NOT NULL THEN 1.0 ELSE 0.0 END AS prior_stroke,
      CAST(coalesce(g.vascular, 0) AS DOUBLE) AS vascular, CAST(coalesce(g.renal, 0) AS DOUBLE) AS renal,
      CAST(coalesce(g.liver, 0) AS DOUBLE) AS liver, CAST(coalesce(g.prior_bleeding, 0) AS DOUBLE) AS prior_bleeding,
      CAST(coalesce(g.alcohol, 0) AS DOUBLE) AS alcohol, CAST(coalesce(g.prior_mi, 0) AS DOUBLE) AS prior_mi,
      ln(1 + coalesce(pm.n_med, 0)) AS prior_med_count_log, ln(1 + coalesce(pv.n_visit, 0)) AS prior_visit_count_log,
      CASE WHEN lower(coalesce(s.admission_type, '')) LIKE '%emer%' OR lower(coalesce(s.admission_type, '')) LIKE '%urgent%' THEN 1.0 ELSE 0.0 END AS visit_emergency,
      {lab('creatinine')} AS creatinine_baseline, {meas('creatinine')} AS creatinine_baseline_measured,
      {lab('hemoglobin')} AS hemoglobin_baseline, {meas('hemoglobin')} AS hemoglobin_baseline_measured,
      {drug_at_index('aspirin|clopidogrel|plavix|ticagrelor|brilinta|prasugrel', 'antiplatelet_at_index')},
      CASE WHEN lower(coalesce(s.language, '')) LIKE '%eng%' THEN 1.0 ELSE 0.0 END AS language_english,
      CASE WHEN lower(coalesce(s.insurance, '')) IN ('private', 'other') THEN 1.0 ELSE 0.0 END AS insurance_private,
      CASE WHEN dayofweek(s.admittime) IN (0, 6) THEN 1.0 ELSE 0.0 END AS admit_dow_weekend,
      CAST(year(s.idx) - 2150 AS DOUBLE) AS index_year_centered,
      {lab('platelet')} AS platelet_baseline, {meas('platelet')} AS platelet_baseline_measured,
      {lab('albumin')} AS albumin_baseline, {meas('albumin')} AS albumin_baseline_measured,
      {lab('alt', True)} AS alt_baseline_log, {meas('alt')} AS alt_baseline_measured,
      {lab('ast', True)} AS ast_baseline_log, {meas('ast')} AS ast_baseline_measured{death_cols}
    FROM s0 s
    LEFT JOIN stroke_event ee USING (subject_id)
    LEFT JOIN contact ct USING (subject_id)
    LEFT JOIN flags_prior g USING (subject_id)
    LEFT JOIN prior_stroke ps USING (subject_id)
    LEFT JOIN pmed pm USING (subject_id)
    LEFT JOIN pvis pv USING (subject_id){nco_join}
    """
    df = con.execute(q).df()
    df["time"] = df["time_raw"].clip(lower=0.1, upper=cap_days).astype(float)
    df.loc[(df["time"] >= cap_days) & (df["time_raw"] > cap_days), "event"] = 0.0
    df = df.drop(columns=["time_raw"]).dropna(subset=["person_id", "A", "event", "time"])
    df = df.sort_values("person_id").reset_index(drop=True)          # SQL row order is not deterministic
    if track == "af_death":
        df = df.rename(columns={"time": "time_stroke", "event": "event_stroke"})
        df["time"] = df.pop("time_death_raw").clip(lower=0.1, upper=cap_days).astype(float)
        df["event"] = df.pop("event_death").astype(float)
        df["time_infection"] = df.pop("time_infection_raw").clip(lower=0.1, upper=cap_days).astype(float)
    if population == "pool":
        df = df.drop(columns=[c for c in ("A", "time", "event", "time_stroke", "event_stroke", "time_infection",
                                          "event_infection") if c in df])
        manifest = {"track": f"mimic_{track}_pool", "population": "first AF admission of subjects EXCLUDED from the cohort "
                    "(prior warfarin or a DOAC during it); adult, discharged alive" + (", not to hospice" if track == "af_death" else ""),
                    "index": "discharge of first AF-flagged admission", "n": int(len(df)), "x_cols": X_COLS,
                    "label_free": "A, time and event are not stored"}
        return df, manifest
    if track == "af_death":
        h = int(horizon_days) if horizon_days else cap_days - 5          # strictly inside the 1-year follow-up
        manifest = {"track": "mimic_af_warfarin_death", "index": "discharge of first AF-flagged admission",
                    "exposure_rule": "pre_index_sameday at date granularity (start <= index AND stop_date >= index_date)",
                    "comparator": "AF, no warfarin at index, no DOAC during index admission, no prior warfarin",
                    "exclusions": "in-hospital death, age < 18, discharge to hospice, stroke admission in (index, index+7 d]",
                    "outcome": f"all-cause death within {cap_days} d of the index discharge (dod: hospital + state records, "
                               "complete to 1 year after the last discharge -> no censoring before cap)",
                    "secondary_outcome": stroke_def + " (time_stroke / event_stroke; death censors)",
                    "negative_control_outcome": "later admission (> index + 7 d) with a PRINCIPAL diagnosis of sepsis, "
                                                "pneumonia (not aspiration), urinary tract infection or cellulitis: "
                                                f"ICD-10 {INFECT10}, ICD-9 {INFECT9} (time_infection / event_infection; "
                                                "death and last contact + 30 d censor, as the stroke endpoint)",
                    "cap_days": cap_days, "horizon_days": h, "horizon_days_stroke": int(round(2 * cap_days / 3)),
                    "horizon_days_infection": int(round(2 * cap_days / 3)),
                    "n": int(len(df)), "n_treated": int(df["A"].sum()), "n_events": int(df["event"].sum()),
                    "event_rate": float(df["event"].mean()), "n_events_stroke": int(df["event_stroke"].sum()),
                    "n_events_infection": int(df["event_infection"].sum()),
                    "frac_time_beyond_h": float((df["time"] > h).mean()), "x_cols": X_COLS, "z_cols": Z_COLS, "w_cols": W_COLS,
                    "excluded_from_W": ["inr (pharmacodynamic read-out of warfarin)"]}
        return df, manifest
    h = int(horizon_days) if horizon_days else int(round(2 * cap_days / 3))
    manifest = {"track": "mimic_af_warfarin_stroke", "index": "discharge of first AF-flagged admission",
                "exposure_rule": "pre_index_sameday at date granularity (start <= index AND stop_date >= index_date)",
                "blanking": "subjects with a stroke admission in (index, index+7 d] EXCLUDED",
                "baseline_window": "labs: last value in the 365 d BEFORE the index ADMISSION (never during the index stay)",
                "comparator": "AF, no warfarin at index, no DOAC during index admission, no prior warfarin",
                "outcome": stroke_def, "cap_days": cap_days, "horizon_days": h,
                "death_handling": "death CENSORS follow-up (net risk)", "n": int(len(df)), "n_treated": int(df["A"].sum()),
                "n_events": int(df["event"].sum()), "event_rate": float(df["event"].mean()),
                "frac_time_beyond_h": float((df["time"] > h).mean()), "x_cols": X_COLS, "z_cols": Z_COLS, "w_cols": W_COLS,
                "excluded_from_W": ["inr (pharmacodynamic read-out of warfarin)"]}
    return df, manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cap-days", type=int, default=365)
    ap.add_argument("--horizon-days", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--track", choices=TRACKS, default="stroke")
    ap.add_argument("--population", choices=POPULATIONS, default="cohort")
    args = ap.parse_args()
    derived = resolve_mimic_derived()
    raw = resolve_mimic_raw()
    df, man = build(derived, raw, cap_days=args.cap_days, horizon_days=args.horizon_days, track=args.track,
                    population=args.population)
    out = Path(args.out) if args.out else results_root() / "mimic" / "cohorts"
    out.mkdir(parents=True, exist_ok=True)
    stem = {"stroke": "mimic_af_warfarin_stroke", "af_death": "mimic_af_warfarin_death"}[args.track]
    stem += "_pool" if args.population == "pool" else ""
    df.to_csv(out / f"{stem}.csv", index=False)
    (out / f"{stem}.manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps({k: v for k, v in man.items() if k not in ("x_cols", "z_cols", "w_cols")}, indent=2))
    print(f"written {out / f'{stem}.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
