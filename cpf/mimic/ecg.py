"""W modality: MIMIC-IV-ECG (open access, ODbL v1.0) for the AF/warfarin cohort.

WINDOW (pre-registration note).  The spec says "ECG in the 7 d before index".  The cohort's
index is the DISCHARGE of the first AF admission, and warfarin is started DURING that stay
(first order: median 49 h after admission; 34% within 24 h; measured).  An in-stay ECG
therefore reflects the treatment course, not the pre-treatment state.  Modality windows are
anchored on the index ADMISSION -- the start of the treatment decision -- identically in
both arms:

    primary      latest ECG in [admittime - 7 d, admittime + 6 h]     (presentation ECG)
    sensitivity  latest ECG in [admittime - 7 d, admittime]           (strictly pre-admission)
    sensitivity  latest ECG in [admittime - 7 d, admittime + 24 h]

Warfarin has no electrophysiological effect within hours, so +6 h only admits the
presentation ECG of patients whose first order came very early (11% of treated by 6 h).

DOWNLOAD window (what fetch_physionet.py pulls): [admittime - 30 d, admittime + 24 h], a
superset of every window above.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LEADS = ("I", "II", "III", "aVR", "aVF", "aVL", "V1", "V2", "V3", "V4", "V5", "V6")


@dataclass(frozen=True)
class EcgWindow:
    name: str
    before_h: float     # hours before admittime
    after_h: float      # hours after admittime


WINDOWS = {
    "primary":  EcgWindow("primary", 7 * 24, 6),
    "pre_adm":  EcgWindow("pre_adm", 7 * 24, 0),
    "adm24":    EcgWindow("adm24", 7 * 24, 24),
    "download": EcgWindow("download", 30 * 24, 24),
}


def load_record_list(ecg_root: Path) -> pd.DataFrame:
    rl = pd.read_csv(Path(ecg_root) / "record_list.csv", parse_dates=["ecg_time"])
    return rl


def match_records(cohort: pd.DataFrame, record_list: pd.DataFrame, window: EcgWindow) -> pd.DataFrame:
    """All ECGs of cohort subjects whose ecg_time falls in the window around index_admittime."""
    c = cohort[["person_id", "index_admittime"]].copy()
    c["index_admittime"] = pd.to_datetime(c["index_admittime"])
    m = record_list.merge(c, left_on="subject_id", right_on="person_id", how="inner")
    dh = (m["ecg_time"] - m["index_admittime"]).dt.total_seconds() / 3600.0
    keep = (dh >= -window.before_h) & (dh <= window.after_h)
    out = m.loc[keep, ["person_id", "study_id", "ecg_time", "path"]].copy()
    out["hours_from_admission"] = dh[keep].to_numpy()
    return out.sort_values(["person_id", "ecg_time"]).reset_index(drop=True)


def choose_one(matched: pd.DataFrame) -> pd.DataFrame:
    """Latest ECG in the window per patient (closest to the treatment decision)."""
    return matched.sort_values(["person_id", "ecg_time"]).groupby("person_id", as_index=False).tail(1).reset_index(drop=True)


def read_ecg(ecg_root: Path, rel_path: str, *, fs_out: int = 500, n_out: int = 5000) -> np.ndarray | None:
    """(12, n_out) float32 in mV, lead order LEADS; NaN segments -> 0. None if unreadable."""
    import wfdb
    try:
        rec = wfdb.rdrecord(str(Path(ecg_root) / rel_path))
    except Exception:  # noqa: BLE001
        return None
    sig = np.asarray(rec.p_signal, dtype=np.float32)            # (n, n_leads)
    names = list(rec.sig_name)
    x = np.zeros((len(LEADS), sig.shape[0]), dtype=np.float32)
    for i, ld in enumerate(LEADS):
        if ld in names:
            x[i] = sig[:, names.index(ld)]
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if rec.fs != fs_out or x.shape[1] != n_out:
        t_in = np.arange(x.shape[1]) / float(rec.fs)
        t_out = np.arange(n_out) / float(fs_out)
        x = np.stack([np.interp(t_out, t_in, ch, right=0.0) for ch in x]).astype(np.float32)
    return x


def build_ecg_tensor(cohort: pd.DataFrame, ecg_root: Path, window: str = "primary", *, cache: Path | None = None):
    """Returns (ecg (n, 12, 5000) float16, available (n,) bool, chosen DataFrame).
    Patients without an ECG in the window get zeros and available=False."""
    if cache is not None and Path(cache).exists():
        z = np.load(cache, allow_pickle=False)
        return z["ecg"], z["available"], pd.read_csv(Path(cache).with_suffix(".chosen.csv"))
    rl = load_record_list(ecg_root)
    chosen = choose_one(match_records(cohort, rl, WINDOWS[window]))
    pos = {pid: i for i, pid in enumerate(cohort["person_id"].tolist())}
    ecg = np.zeros((len(cohort), len(LEADS), 5000), dtype=np.float16)
    avail = np.zeros(len(cohort), dtype=bool)
    for r in chosen.itertuples():
        x = read_ecg(ecg_root, r.path)
        if x is not None:
            ecg[pos[r.person_id]] = x.astype(np.float16)
            avail[pos[r.person_id]] = True
    n_missing = int(len(chosen) - avail.sum())
    if cache is not None and n_missing == 0:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, ecg=ecg, available=avail)
        chosen.to_csv(Path(cache).with_suffix(".chosen.csv"), index=False)
    elif cache is not None:
        # never cache a tensor built from an unfinished download: it would be reused later as if complete
        import warnings
        warnings.warn(f"{n_missing} of {len(chosen)} chosen ECG records are not on disk yet; tensor NOT cached "
                      f"(those patients are marked unavailable for this run only)")
    return ecg, avail, chosen
