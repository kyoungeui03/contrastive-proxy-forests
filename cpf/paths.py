"""Where things live.  Every location can be overridden by an environment variable; the defaults sit under the
repository (data/ for inputs, results/ for run outputs), both ignored by git."""
from __future__ import annotations

import os
from pathlib import Path

CPF_ROOT = Path(__file__).resolve().parents[1]


def _first_existing(cands, probe):
    for c in cands:
        if not c:
            continue
        p = Path(c).expanduser()
        if probe(p):
            return p
    return None


def resolve_engine_root() -> Path:
    """The NC-CSF engine (must contain censored/final_censored_model.py): $CPF_NCCSF_ROOT, else the snapshot vendored
    in external/nccsf."""
    p = _first_existing(
        [os.environ.get("CPF_NCCSF_ROOT"), CPF_ROOT / "external" / "nccsf"],
        lambda p: (p / "censored" / "final_censored_model.py").is_file(),
    )
    if p is None:
        raise FileNotFoundError(f"NC-CSF engine not found under {CPF_ROOT / 'external' / 'nccsf'} "
                                "(or set CPF_NCCSF_ROOT to a checkout of github.com/kyoungeui03/nccsf at b9a8ee3).")
    return p


def resolve_mimic_derived() -> Path:
    """The derived MIMIC-IV tables (core_admissions, diagnosis_flags, target_meds, target_labs; parquet) that
    `python -m cpf.mimic.derived` builds from the hosp module: $CPF_MIMIC_DERIVED, else data/mimiciv/derived."""
    p = _first_existing(
        [os.environ.get("CPF_MIMIC_DERIVED"), CPF_ROOT / "data" / "mimiciv" / "derived"],
        lambda p: (p / "core_admissions.parquet").is_file(),
    )
    if p is None:
        raise FileNotFoundError("derived MIMIC-IV tables not found: run `python -m cpf.mimic.derived` "
                                "or set CPF_MIMIC_DERIVED.")
    return p


def resolve_mimic_raw() -> Path | None:
    """MIMIC-IV 3.1, the directory holding hosp/: $CPF_MIMIC_RAW, else data/mimiciv/3.1."""
    return _first_existing(
        [os.environ.get("CPF_MIMIC_RAW"), CPF_ROOT / "data" / "mimiciv" / "3.1"],
        lambda p: (p / "hosp").is_dir(),
    )


def mimic_ecg_root() -> Path:
    """MIMIC-IV-ECG 1.0 (record_list.csv and the WFDB files): $CPF_MIMIC_ECG, else data/mimic-iv-ecg/1.0."""
    return Path(os.environ.get("CPF_MIMIC_ECG", CPF_ROOT / "data" / "mimic-iv-ecg" / "1.0")).expanduser()


def mimic_note_root() -> Path:
    """MIMIC-IV-Note 2.2 (discharge.csv.gz, radiology.csv.gz): $CPF_MIMIC_NOTE, else data/mimic-iv-note/2.2/note."""
    return Path(os.environ.get("CPF_MIMIC_NOTE", CPF_ROOT / "data" / "mimic-iv-note" / "2.2" / "note")).expanduser()


def results_root() -> Path:
    p = Path(os.environ.get("CPF_RESULTS", CPF_ROOT / "results")).expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p
