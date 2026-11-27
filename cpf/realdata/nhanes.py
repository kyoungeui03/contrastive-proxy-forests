"""NHANES 2003-2006 (public domain; mortality linkage through 2019-12-31) -> healthy-user benchmark bundles.

  A   supp   (primary)   any dietary supplement in the past 30 days (DSQ1 DSD010)      RCT benchmark: ~ null
                         (multivitamin PHS II: no significant mortality reduction; vitamin D / omega-3 VITAL)
      mvm    (secondary) multivitamin / multimineral product (DSQ2 names) vs no supplement at all
      statin (secondary) any statin in the prescription file (RXQ_RX)                  RCT benchmark: benefit (CTT)
  Y   all-cause death; time = months from the examination (PERMTH_EXM, MORTSTAT)
  Z   24-h dietary recall (day 1, reliable recalls): the day's foods in eating order as 3-digit USDA food-code
      groups (token sequence) -- diet reflects health consciousness, the classic healthy-user confounder
  W   7-day minute-level accelerometry (ActiGraph 7164): 15-min mean log(1 + counts) over worn minutes, 7 x 96 = 672
      values -- physical function / frailty, which drives mortality
  X   age, sex, race/ethnicity, education, income-to-poverty ratio, BMI, smoking, diabetes, hypertension,
      cardiovascular disease, cancer history, survey cycle (missing indicators where needed)
      sensitivity: + self-rated general health (HUQ010), itself a partial measure of the latent health status
Cohort: age >= 40 at the exam, eligible for mortality linkage, >= 4 valid accelerometer days (>= 10 h worn; non-wear
= >= 60 consecutive zero-count minutes), a reliable day-1 recall.  Stage-1 POOL: the same criteria at ages 20-39
(disjoint from the cohort, so exclusion is inherited exactly).
Assumption caveat: diet can affect mortality directly, which violates Z _||_ Y | A, U, X -- the structure of the
synthetic ZY scenario.
"""
from __future__ import annotations

import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .common import realdata_root, save_bundle

RAW = "nhanes/raw"
CACHE = "nhanes/cache"
CYCLES = (("C", 2003), ("D", 2005))
SEQ_LEN = 32
BIN_MIN = 15
STATINS = ("ATORVASTATIN", "SIMVASTATIN", "PRAVASTATIN", "LOVASTATIN", "FLUVASTATIN", "ROSUVASTATIN", "CERIVASTATIN",
           "PITAVASTATIN")
MVM_KEYS = ("MULTI", "CENTRUM", "ONE A DAY", "ONE-A-DAY", "THERAGRAN", "MULTIPLE VITAMIN", "PRENATAL")
# fixed-width layout of the 2019 public-use linked mortality files (NCHS LMF documentation / R read-in program)
MORT_COLS = {"SEQN": (1, 6), "ELIGSTAT": (15, 15), "MORTSTAT": (16, 16), "UCOD_LEADING": (17, 19), "PERMTH_EXM": (46, 48)}
# UCOD_LEADING (underlying cause, NCHS 10-group recode): 1 heart disease, 2 cancer, 3 chronic lower respiratory, 4 accidents,
# 5 cerebrovascular, 6 Alzheimer, 7 diabetes, 8 influenza / pneumonia, 9 nephritis, 10 all other; blank for the living.
# Checked on all five files: every decedent has a code in 1-10 and no living participant has one.
CVD_CODES = (1, 5)


def _raw(p) -> Path:
    return realdata_root() / RAW / p


def _cache(p) -> Path:
    q = realdata_root() / CACHE / p
    q.parent.mkdir(parents=True, exist_ok=True)
    return q


def _xpt(name, cols=None) -> pd.DataFrame:
    d = pd.read_sas(_raw(name), format="xport", encoding="latin-1")
    return d if cols is None else d[[c for c in cols if c in d.columns]]


def _tag(cycles) -> str:
    """Cache-name suffix: empty for the original 2003-2006 cycles, so their caches stay valid."""
    return "" if tuple(cycles) == CYCLES else "_" + "".join(s for s, _ in cycles)


def load_mortality(cycles=CYCLES) -> pd.DataFrame:
    parts = []
    for s, y in cycles:
        f = _raw(f"NHANES_{y}_{y + 1}_MORT_2019_PUBLIC.dat")
        colspecs = [(a - 1, b) for a, b in MORT_COLS.values()]
        d = pd.read_fwf(f, colspecs=colspecs, names=list(MORT_COLS), dtype=str)
        parts.append(d.apply(pd.to_numeric, errors="coerce"))
    m = pd.concat(parts).set_index("SEQN")
    bad = ~m["ELIGSTAT"].isin([1, 2, 3])
    if bad.mean() > 0.01:
        raise ValueError(f"mortality file layout check failed: {bad.mean():.1%} rows with ELIGSTAT outside 1-3")
    return m


# ---------------------------------------------------------------------------
# accelerometry: minute counts -> wear time -> 7 x 96 profile
# ---------------------------------------------------------------------------
def _paxraw_xpt(s) -> Path:
    x = _raw(f"paxraw_{s.lower()}.xpt")
    if not x.exists():
        with zipfile.ZipFile(_raw(f"PAXRAW_{s}.zip")) as z:
            member = [m for m in z.namelist() if m.lower().endswith(".xpt")][0]
            with z.open(member) as src, open(x, "wb") as dst:
                while chunk := src.read(1 << 24):
                    dst.write(chunk)
    return x


def _nonwear(counts: np.ndarray, min_run: int = 60) -> np.ndarray:
    """True where the minute lies in a run of >= `min_run` consecutive zero counts (Troiano et al. 2008)."""
    z = np.concatenate([[0], (counts == 0).astype(np.int8), [0]])
    d = np.diff(z)
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    out = np.zeros(len(counts), bool)
    for a, b in zip(starts, ends):
        if b - a >= min_run:
            out[a:b] = True
    return out


def accel_profiles(s: str, log=print) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(seqn, profile (n, 7*96) float16, n_valid_days) for cycle `s`; cached."""
    c = _cache(f"accel_{s}.npz")
    if c.exists():
        z = np.load(c)
        return z["seqn"], z["profile"], z["valid_days"]
    x = _paxraw_xpt(s)
    log(f"accelerometry {s}: reading {x.name} in chunks ...")
    cols = ["SEQN", "PAXSTAT", "PAXCAL", "PAXN", "PAXINTEN"]
    per_day, bins = 1440, 1440 // BIN_MIN
    seqns, profs, ndays = [], [], []

    def finish(sq, a):                       # a: (rows, 4) = PAXSTAT, PAXCAL, PAXN, PAXINTEN of ONE participant
        cnt = np.full(7 * per_day, np.nan)
        n = a[:, 2].astype(int) - 1
        ok = (n >= 0) & (n < 7 * per_day) & (a[:, 0] == 1) & (a[:, 1] == 1)    # reliable + calibrated minutes
        cnt[n[ok]] = a[ok, 3]
        worn = np.isfinite(cnt) & ~_nonwear(np.nan_to_num(cnt, nan=0.0))
        lc = np.where(worn, np.log1p(np.clip(np.nan_to_num(cnt), 0, None)), np.nan).reshape(7, bins, BIN_MIN)
        with warnings.catch_warnings():                                      # all-NaN bins (never worn)
            warnings.simplefilter("ignore", RuntimeWarning)
            day_prof = np.nanmean(lc, axis=2)                                   # (7, 96), NaN where never worn
            valid = worn.reshape(7, per_day).sum(1) >= 600
            if valid.any():
                mean_day = np.nanmean(np.where(valid[:, None], day_prof, np.nan), axis=0)
                day_prof = np.where(valid[:, None], day_prof, mean_day[None, :])
        seqns.append(int(sq)); ndays.append(int(valid.sum()))
        profs.append(np.nan_to_num(day_prof, nan=0.0).ravel().astype(np.float16))

    carry = None                             # rows of the participant that straddles a chunk boundary
    for chunk in pd.read_sas(x, format="xport", chunksize=2_000_000):
        arr = chunk[cols].to_numpy(np.float64)
        if carry is not None:
            arr = np.concatenate([carry, arr])
        sq = arr[:, 0]
        cut = np.flatnonzero(np.diff(sq) != 0) + 1                             # file is sorted by SEQN
        starts, ends = np.r_[0, cut], np.r_[cut, len(arr)]
        for a_, b_ in zip(starts[:-1], ends[:-1]):
            finish(sq[a_], arr[a_:b_, 1:])
        carry = arr[starts[-1]:]
    if carry is not None and len(carry):
        finish(carry[0, 0], carry[:, 1:])
    prof = np.stack(profs)
    ndays = np.asarray(ndays, np.int16)
    seq = np.asarray(seqns, np.int64)
    np.savez_compressed(c, seqn=seq, profile=prof, valid_days=ndays)
    log(f"accelerometry {s}: {len(seq)} participants, >= 4 valid days: {(ndays >= 4).mean():.1%}")
    return seq, prof, ndays


# ---------------------------------------------------------------------------
# diet: day-1 recall -> food-group token sequence
# ---------------------------------------------------------------------------
def diet_tokens(log=print, cycles=CYCLES) -> tuple[np.ndarray, np.ndarray, int]:
    """(seqn, tokens (n, SEQ_LEN) int, vocab) over the cycles; 0 = padding; reliable recalls only; cached."""
    c = _cache(f"diet_tokens{_tag(cycles)}.npz")
    if c.exists():
        z = np.load(c)
        return z["seqn"], z["tokens"], int(z["vocab"])
    parts = []
    for s, _ in cycles:
        d = _xpt(f"DR1IFF_{s}.xpt", ["SEQN", "DR1ILINE", "DR1DRSTZ", "DR1_020", "DR1IFDCD"])
        parts.append(d[d["DR1DRSTZ"] == 1])
    d = pd.concat(parts)
    d["grp"] = (d["DR1IFDCD"] // 100_000).astype(int)                         # 8-digit food code -> 3-digit group
    groups = np.sort(d["grp"].unique())
    gidx = {g: i + 1 for i, g in enumerate(groups)}
    d = d.sort_values(["SEQN", "DR1_020", "DR1ILINE"])
    seqs = d.groupby("SEQN")["grp"].apply(lambda g: [gidx[v] for v in g][:SEQ_LEN])
    tok = np.zeros((len(seqs), SEQ_LEN), np.int16)
    for i, v in enumerate(seqs.to_numpy()):
        tok[i, :len(v)] = v
    seq = seqs.index.to_numpy(np.int64)
    np.savez_compressed(c, seqn=seq, tokens=tok, vocab=len(groups) + 1)
    log(f"diet: {len(seq)} reliable day-1 recalls, {len(groups)} food groups, median foods "
        f"{int(np.median((tok > 0).sum(1)))}")
    return seq, tok, len(groups) + 1


# ---------------------------------------------------------------------------
# covariates and exposures
# ---------------------------------------------------------------------------
def covariates(cycles=CYCLES) -> pd.DataFrame:
    """One row per participant; cycle_<s> indicators for every cycle but the first.  The supplement file (DSQ1) is
    optional: the spirometry cycles are downloaded for the statin benchmark only."""
    rows = []
    for s, _ in cycles:
        demo = _xpt(f"DEMO_{s}.xpt", ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH1", "DMDEDUC2", "INDFMPIR"]).set_index("SEQN")
        for f, cols in ((f"BMX_{s}.xpt", ["SEQN", "BMXBMI"]), (f"SMQ_{s}.xpt", ["SEQN", "SMQ020", "SMQ040"]),
                        (f"DIQ_{s}.xpt", ["SEQN", "DIQ010"]), (f"BPQ_{s}.xpt", ["SEQN", "BPQ020"]),
                        (f"MCQ_{s}.xpt", ["SEQN", "MCQ160B", "MCQ160C", "MCQ160E", "MCQ160F", "MCQ220"]),
                        (f"HUQ_{s}.xpt", ["SEQN", "HUQ010"]), (f"DSQ1_{s}.xpt", ["SEQN", "DSD010"])):
            if f.startswith("DSQ1") and not _raw(f).exists():
                continue
            demo = demo.join(_xpt(f, cols).set_index("SEQN"), how="left")
        for s2, _ in cycles[1:]:
            demo[f"cycle_{s2.lower()}"] = float(s == s2)
        rows.append(demo)
    d = pd.concat(rows)
    out = pd.DataFrame(index=d.index)
    out["age"] = d["RIDAGEYR"]
    out["male"] = (d["RIAGENDR"] == 1).astype(float)
    for k, nm in ((1, "mexam"), (2, "othhisp"), (4, "nhblack"), (5, "othrace")):
        out[f"race_{nm}"] = (d["RIDRETH1"] == k).astype(float)
    edu = d["DMDEDUC2"].where(d["DMDEDUC2"].isin([1, 2, 3, 4, 5]))
    out["educ"], out["educ_missing"] = edu, edu.isna().astype(float)
    out["pir"], out["pir_missing"] = d["INDFMPIR"], d["INDFMPIR"].isna().astype(float)
    out["bmi"], out["bmi_missing"] = d["BMXBMI"], d["BMXBMI"].isna().astype(float)
    out["smk_former"] = ((d["SMQ020"] == 1) & (d["SMQ040"] == 3)).astype(float)
    out["smk_current"] = ((d["SMQ020"] == 1) & d["SMQ040"].isin([1, 2])).astype(float)
    out["diabetes"] = (d["DIQ010"] == 1).astype(float)
    out["hypertension"] = (d["BPQ020"] == 1).astype(float)
    out["cvd"] = (d[["MCQ160B", "MCQ160C", "MCQ160E", "MCQ160F"]] == 1).any(axis=1).astype(float)
    out["cancer"] = (d["MCQ220"] == 1).astype(float)
    for s2, _ in cycles[1:]:
        out[f"cycle_{s2.lower()}"] = d[f"cycle_{s2.lower()}"]
    gh = d["HUQ010"].where(d["HUQ010"].isin([1, 2, 3, 4, 5]))
    out["self_rated_health"], out["srh_missing"] = gh, gh.isna().astype(float)
    out["any_supplement"] = d["DSD010"].map({1.0: 1.0, 2.0: 0.0}) if "DSD010" in d else np.nan
    return out


def exposures(cycles=CYCLES) -> pd.DataFrame:
    e = []
    for s, _ in cycles:
        rx = _xpt(f"RXQ_RX_{s}.xpt", ["SEQN", "RXDDRUG"])
        st = rx.assign(st=rx["RXDDRUG"].astype(str).str.upper().str.contains("|".join(STATINS))).groupby("SEQN")["st"].max()
        part = pd.DataFrame({"statin": st.astype(float)})
        if _raw(f"DSQ2_{s}.xpt").exists():
            ds = _xpt(f"DSQ2_{s}.xpt", ["SEQN", "DSDSUPP"])
            names = ds["DSDSUPP"].astype(str).str.upper()
            mv = ds.assign(mv=names.apply(lambda t: any(k in t for k in MVM_KEYS))).groupby("SEQN")["mv"].max()
            part = part.join(pd.DataFrame({"mvm": mv.astype(float)}), how="outer")
        else:
            part["mvm"] = np.nan
        e.append(part)
    return pd.concat(e)


# ---------------------------------------------------------------------------
# spirometry (2007-2012): raw curves -> best acceptable pre-bronchodilator flow-time curve
# ---------------------------------------------------------------------------
X_MAIN = ["age", "male", "race_mexam", "race_othhisp", "race_nhblack", "race_othrace", "educ", "educ_missing", "pir",
          "pir_missing", "bmi", "bmi_missing", "smk_former", "smk_current", "diabetes", "hypertension", "cvd", "cancer",
          "cycle_d"]
X_SENS_ADD = ["self_rated_health", "srh_missing"]
STANDARDIZE = {"age", "educ", "pir", "bmi", "self_rated_health"}


def _x_matrix(df: pd.DataFrame, cols) -> np.ndarray:
    M = df[cols].copy()
    for c in cols:
        if c in STANDARDIZE:
            v = M[c].astype(float)
            M[c] = ((v - v.mean()) / (v.std() + 1e-9)).fillna(0.0)
    return M.fillna(0.0).to_numpy(np.float32)


def build(exposure: str = "supp", log=print, pool_min_age: int = 20) -> Path:
    """pool_min_age = 6: the declared pool-size sensitivity (bundle *_pool6; accelerometry and diet recalls start at 6)."""
    mort, cov, ex = load_mortality(), covariates(), exposures()
    dseq, dtok, vocab = diet_tokens(log)
    acc = [accel_profiles(s, log) for s, _ in CYCLES]
    aseq = np.concatenate([a[0] for a in acc]); aprof = np.concatenate([a[1] for a in acc])
    adays = np.concatenate([a[2] for a in acc])
    df = cov.join(mort, how="left").join(ex, how="left")
    df["statin"] = df["statin"].fillna(0.0); df["mvm"] = df["mvm"].fillna(0.0)
    has_acc = pd.Series(adays >= 4, index=aseq)
    has_diet = pd.Series(True, index=dseq)
    ok = df.index.isin(has_acc.index[has_acc]) & df.index.isin(has_diet.index) & df["age"].notna()
    df = df[ok]
    if exposure == "supp":
        a = df["any_supplement"]
    elif exposure == "mvm":         # multivitamin users vs people taking NO supplement at all
        a = pd.Series(np.where(df["mvm"] == 1, 1.0, np.where(df["any_supplement"] == 0, 0.0, np.nan)), index=df.index)
    elif exposure == "statin":
        a = df["statin"]
    else:
        raise ValueError(exposure)
    pool = df[(df["age"] >= pool_min_age) & (df["age"] < 40)]
    coh = df[(df["age"] >= 40) & (df["ELIGSTAT"] == 1) & df["MORTSTAT"].isin([0, 1]) & df["PERMTH_EXM"].notna()
             & a.reindex(df.index).notna()]
    coh = coh[coh["PERMTH_EXM"] > 0]
    log(f"NHANES {exposure}: cohort {len(coh)} (age >= 40), Stage-1 pool {len(pool)} (age {pool_min_age}-39)")
    ti = pd.Series(np.arange(len(dseq)), index=dseq); ai = pd.Series(np.arange(len(aseq)), index=aseq)
    tok = lambda idx: dtok[ti.reindex(idx).to_numpy()]                       # noqa: E731
    wav = lambda idx: aprof[ai.reindex(idx).to_numpy()]                      # noqa: E731
    xc = X_MAIN + X_SENS_ADD
    arrays = {"pool_Z": tok(pool.index), "pool_W": wav(pool.index), "pool_X": _x_matrix(pool, X_MAIN),
              "ana_Z": tok(coh.index), "ana_W": wav(coh.index), "ana_X": _x_matrix(coh, xc),
              "ana_ids": coh.index.to_numpy(np.int64), "ana_A": a.reindex(coh.index).to_numpy(np.int8),
              "ana_time": coh["PERMTH_EXM"].to_numpy(float), "ana_event": coh["MORTSTAT"].to_numpy(np.int8)}
    bench = {"supp": {"source": "RCTs of common supplements on mortality are null or near-null: multivitamin PHS II (Gaziano, JAMA 2012; "
                                "cancer mortality HR 0.88, 0.77-1.01; total mortality not significantly reduced), vitamin D / "
                                "omega-3 VITAL (to verify)", "expected": "null (tau ~ 0)"},
             "mvm": {"source": "PHS II multivitamin RCT (Gaziano, JAMA 2012): no significant mortality reduction",
                     "expected": "null (tau ~ 0)"},
             "statin": {"source": "CTT 2010 (Lancet): all-cause mortality RR 0.90 (0.87-0.93) per 1.0 mmol/L LDL reduction",
                        "expected": "modest benefit (tau > 0)"}}[exposure]
    man = {"kind": "benchmark", "z_kind": "tokens", "w_kind": "waveform",
           "z_meta": {"vocab": int(vocab), "seq_len": SEQ_LEN}, "w_meta": {},
           "z_desc": f"day-1 24-h dietary recall: food-group tokens in eating order (vocab {vocab}, length {SEQ_LEN})",
           "w_desc": f"7-day accelerometry: {BIN_MIN}-min mean log(1+counts) over worn minutes, 7 x {1440 // BIN_MIN}",
           "x_cols": xc, "x_main": X_MAIN, "x_sensitivity_add": X_SENS_ADD, "pool_x_cols": X_MAIN,
           "time_unit": "months", "horizon_default": 120.0, "exposure": exposure,
           "n_pool": int(len(pool)), "n_analysis": int(len(coh)), "benchmark": bench,
           "assumption_caveat": "diet may affect mortality directly (Z exclusion violated, cf. synthetic ZY)",
           "source": "NHANES 2003-2004 / 2005-2006 (CDC NCHS, public domain) + 2019 public-use linked mortality"}
    p = save_bundle(f"nhanes_{exposure}" + (f"_pool{pool_min_age}" if pool_min_age != 20 else ""), arrays, man)
    log(f"saved {p}: n={len(coh)}, treated {arrays['ana_A'].mean():.1%}, deaths {arrays['ana_event'].mean():.1%}, "
        f"median follow-up {np.median(arrays['ana_time']):.0f} months")
    return p


# ---------------------------------------------------------------------------
# conventional NC-CSF on the same cohorts: hand-picked TABULAR negative controls (declared before any run).
# U = latent health status / frailty and health consciousness.
#   Z (treatment side): health-care engagement -- the route to a prescription or to supplement advice, with no direct
#     effect on death (screening, a usual source of care, visits, a hospital stay).
#   W (outcome side): survey self-reports of health, function and chronic lung / joint disease -- they track frailty and
#     predict death, are not changed by the exposure, and a prescriber never sees the survey answers.
# None of these variables is in X; every version uses X main (the CPF / NC-CSF-PCA runs use the same rows and X).
# ---------------------------------------------------------------------------
TAB_BLOCKS = {
    "Z_access": ["chol_checked", "routine_care"],
    "Z_util": ["hc_visits", "hosp_1y"],
    "W_srh": ["srh", "health_worse"],
    "W_func": ["walk_equipment", "any_limitation", "mobility_difficulty"],
    "W_comorb": ["arthritis", "copd"],
}
TAB_VERSIONS = {
    "t1": (["Z_access"], ["W_srh"], "health-care access (Z) x self-rated health (W)"),
    "t2": (["Z_access"], ["W_func"], "health-care access (Z) x functional limitation (W)"),
    "t3": (["Z_util"], ["W_comorb"], "health-care use (Z) x chronic comorbidity (W)"),
    "t4": (["Z_access", "Z_util"], ["W_srh", "W_func", "W_comorb"], "every candidate on its side"),
}
MOBILITY_ITEMS = ("PFQ061B", "PFQ061C", "PFQ061H", "PFQ061I", "PFQ061J")   # quarter mile, 10 steps, between rooms,
                                                                            # armless chair, in/out of bed


def tabular_controls(cycles=CYCLES) -> pd.DataFrame:
    """The candidate negative-control variables, coded 0/1 or ordinal, NaN where refused / don't know / not asked."""
    rows = []
    for s, _ in cycles:
        d = _xpt(f"BPQ_{s}.xpt", ["SEQN", "BPQ060", "BPQ080"]).set_index("SEQN")
        for f, cols in ((f"HUQ_{s}.xpt", ["SEQN", "HUQ010", "HUQ020", "HUQ030", "HUQ050", "HUQ071"]),
                        (f"MCQ_{s}.xpt", ["SEQN", "MCQ160A", "MCQ160G", "MCQ160K"]),
                        (f"PFQ_{s}.xpt", ["SEQN", "PFQ049", "PFQ054", "PFQ057", "PFQ059", *MOBILITY_ITEMS])):
            d = d.join(_xpt(f, cols).set_index("SEQN"), how="outer")
        rows.append(d)
    d = pd.concat(rows)
    yn = lambda v: v.map({1.0: 1.0, 2.0: 0.0})                                   # noqa: E731  (7 / 9 -> NaN)
    out = pd.DataFrame(index=d.index)
    # BPQ060 is skipped for people already told their cholesterol is high (BPQ080 = 1): they have been checked
    out["chol_checked"] = yn(d["BPQ060"]).where(d["BPQ080"] != 1, 1.0)
    out["routine_care"] = d["HUQ030"].map({1.0: 1.0, 3.0: 1.0, 2.0: 0.0})
    v = d["HUQ050"].round()                                                      # SAS stores 0 as 5.4e-79
    out["hc_visits"] = v.where(v.between(0, 5))
    out["hosp_1y"] = yn(d["HUQ071"])
    out["srh"] = d["HUQ010"].where(d["HUQ010"].isin([1, 2, 3, 4, 5]))
    out["health_worse"] = d["HUQ020"].map({2.0: 1.0, 1.0: 0.0, 3.0: 0.0})
    out["walk_equipment"] = yn(d["PFQ054"])
    # PFQ059 is skipped once PFQ049 / 054 / 057 reported a limitation, so "any limitation" pools the four questions
    lim = d[["PFQ049", "PFQ054", "PFQ057", "PFQ059"]]
    out["any_limitation"] = (lim == 1).any(axis=1).astype(float).where(lim.isin([1, 2]).any(axis=1))
    # difficulty = some / much / unable (2-4); an item that was not asked (skip pattern: no limitation reported) is 0
    out["mobility_difficulty"] = sum(d[c].isin([2, 3, 4]).astype(float) for c in MOBILITY_ITEMS)
    out["arthritis"] = yn(d["MCQ160A"])
    out["copd"] = ((d["MCQ160G"] == 1) | (d["MCQ160K"] == 1)).astype(float).where(d["MCQ160G"].isin([1, 2]) | d["MCQ160K"].isin([1, 2]))
    return out


def _tab_matrix(ids, cycles, label):
    """The candidate controls of the analysis rows: missing values set to the cohort median, each column z-scored."""
    tab = tabular_controls(cycles).reindex(ids)
    if tab.isna().all(axis=1).any():
        raise ValueError(f"{label}: {int(tab.isna().all(axis=1).sum())} rows have no questionnaire record -- wrong cycles?")
    miss = {c: float(tab[c].isna().mean()) for c in tab}
    tab = tab.fillna(tab.median())
    return (tab - tab.mean()) / (tab.std() + 1e-9), miss


def _tab_versions(tab, arrays) -> dict:
    versions = {}
    for v, (zb, wb, why) in TAB_VERSIONS.items():
        zc = [c for b in zb for c in TAB_BLOCKS[b]]
        wc = [c for b in wb for c in TAB_BLOCKS[b]]
        arrays[f"ana_Ztab__{v}"] = tab[zc].to_numpy(np.float32)
        arrays[f"ana_Wtab__{v}"] = tab[wc].to_numpy(np.float32)
        versions[v] = {"z_cols": zc, "w_cols": wc, "rationale": why}
    return versions


def build_tab(base: str = "nhanes_statin", cycles=CYCLES, log=print) -> Path:
    """<base>_tab = the <base> bundle (same rows, X, A, time, event, modalities) plus, per version in TAB_VERSIONS,
    ana_Ztab__<v> / ana_Wtab__<v>: the hand-picked controls, missing values set to the cohort median, each column
    z-scored on the cohort.  `cycles` must be the base bundle's survey cycles (SPIRO_CYCLES for nhanes_spiro_*)."""
    from .common import load_bundle
    arrays, man = load_bundle(base)
    ids = pd.Index(arrays["ana_ids"])
    tab, miss = _tab_matrix(ids, cycles, base)
    versions = _tab_versions(tab, arrays)
    man = {k: man[k] for k in man if k not in ("name", "arrays")}
    man.update(tab_versions=versions, tab_missing_rate=miss, tab_source="BPQ060/080; HUQ010/020/030/050/071; MCQ160A/G/K; "
               "PFQ049/054/057/059/061B,C,H,I,J (NHANES " + ", ".join(f"{y}-{y + 1}" for _, y in cycles) + ")")
    p = save_bundle(f"{base}_tab", arrays, man)
    log(f"saved {p}: {len(ids)} rows, versions {list(versions)}; missing rates " +
        ", ".join(f"{c} {r:.0%}" for c, r in miss.items() if r > 0.005))
    return p


