"""Z modality: MIMIC-IV-Note (CREDENTIALED -- needs your own PhysioNet credentialing + DUA).

Expected files under CPF_MIMIC_NOTE (MIMIC-IV-Note v2.2 layout):
    note/discharge.csv.gz   note_id, subject_id, hadm_id, note_type ('DS'), note_seq, charttime, storetime, text
    note/radiology.csv.gz   same columns, note_type 'RR' (+ 'AR' addenda)
(either directly in CPF_MIMIC_NOTE or in a `note/` subfolder).

WINDOW (pre-registration note, mirrors cpf.mimic.ecg).  "Notes in the 30 d before index" is
read as "before the treatment decision", anchored on the index ADMISSION:
    included  discharge summaries of EARLIER admissions with charttime in [admittime-30 d, admittime)
              radiology reports with charttime in [admittime-30 d, admittime + 6 h]
    excluded  the index stay's own discharge summary, ALWAYS: it is written at the index and
              lists the discharge medications, i.e. it records A itself.
Only ~5% of the cohort has an earlier admission within 30 d (measured), so in practice Z is
mostly the presentation radiology (chest X-ray / head CT) plus prior summaries when present.

TRANSCRIPTION FILTER.  Notes copy ECG findings ("EKG: AF with RVR, QTc 470").
Sentences with ECG vocabulary are DROPPED before encoding, so Z cannot simply re-read W.
Sentences with treatment words (warfarin, INR, anticoagulation, ...) are DROPPED too:
masking would leave "Started on [MASK]", which still records that A happened.  `filter_report` returns only COUNTS -- never the text -- so nothing patient-level is
printed (PhysioNet DUA: raw notes must not be sent to third-party services, which includes
pasting them into an AI assistant).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cpf.paths import mimic_note_root


class NotAvailable(RuntimeError):
    pass


ECG_SENTENCE = re.compile(
    r"\b(e\.?k\.?g|e\.?c\.?g|electrocardiogra\w*|telemetry|tele\b|rhythm strip|holter|"
    r"qtc?\b|qt interval|qrs|pr interval|st[- ]?(segment|elevation|depression|changes?)|t[- ]?wave|"
    r"bundle branch|[lr]bbb|ivcd|axis deviation|left axis|right axis|lvh by voltage|paced rhythm|"
    r"av block|first[- ]degree|wenckebach|pvcs?\b|pacs?\b|rvr\b|rapid ventricular|ventricular rate|"
    r"heart rate|hr\s*:?\s*\d+|\d+\s*bpm|sinus (rhythm|tach\w*|brady\w*)|normal sinus|nsr|"
    r"atrial (fib\w*|flutter)|a[- ]?fib\b|a[- ]?flutter)\b",
    re.IGNORECASE)
TREATMENT_TERMS = re.compile(
    r"\b(warfarin|coumadin|jantoven|anticoag\w*|a/c\b|inr\b|pt/inr|n?oacs?|doacs?|apixaban|eliquis|rivaroxaban|xarelto|"
    r"dabigatran|pradaxa|edoxaban|savaysa|heparin|enoxaparin|lovenox|dalteparin|fragmin|fondaparinux|bridg\w+)\b", re.IGNORECASE)
FILTER_VERSION = __import__("hashlib").sha1((ECG_SENTENCE.pattern + "|" + TREATMENT_TERMS.pattern).encode()).hexdigest()[:8]
TREATMENT_VOCAB = {"anticoagulation": TREATMENT_TERMS}
SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+")


def note_root() -> Path:
    r = mimic_note_root()                # $CPF_MIMIC_NOTE; MIMIC-IV-Note is credentialed (PhysioNet)
    for cand in (r, r / "note"):
        if (cand / "discharge.csv.gz").exists() and (cand / "radiology.csv.gz").exists():
            return cand
    raise NotAvailable(f"discharge.csv.gz / radiology.csv.gz not found under {r} (or {r / 'note'}).")


def filter_text(text: str, treatment: re.Pattern = TREATMENT_TERMS) -> tuple[str, dict]:
    """Drop ECG-transcription sentences and sentences naming the treatment. Returns (text, counts)."""
    sents = [s for s in SENT_SPLIT.split(text or "") if s.strip()]
    kept, dropped, dropped_tx = [], 0, 0
    for s in sents:
        if ECG_SENTENCE.search(s):
            dropped += 1
            continue
        if treatment.search(s):
            dropped_tx += 1
            continue
        kept.append(s)
    out = " ".join(kept)
    return out, {"sentences": len(sents), "dropped_ecg": dropped, "dropped_treatment": dropped_tx,
                 "chars_in": len(text or ""), "chars_out": len(out)}


@dataclass(frozen=True)
class NoteWindow:
    name: str
    before_h: float = 30 * 24
    after_h_radiology: float = 6
    include_prior_discharge: bool = True


WINDOWS = {"primary": NoteWindow("primary"), "pre_adm": NoteWindow("pre_adm", after_h_radiology=0),
           "adm24": NoteWindow("adm24", after_h_radiology=24)}


def collect_notes(cohort: pd.DataFrame, root: Path, window: str = "primary", chunksize: int = 200_000,
                  treatment: re.Pattern = TREATMENT_TERMS):
    """Per-patient filtered text in the window. Streams the gz CSVs (they do not fit in RAM as
    one frame on a laptop).  Returns (texts list[str] aligned to cohort rows, counts DataFrame).
    `treatment` = the sentences to drop for naming the treatment (TREATMENT_VOCAB; default = anticoagulation)."""
    w = WINDOWS[window]
    c = cohort[["person_id", "index_hadm_id", "index_admittime"]].copy()
    c["index_admittime"] = pd.to_datetime(c["index_admittime"])
    adm = dict(zip(c["person_id"], c["index_admittime"]))
    idx_hadm = dict(zip(c["person_id"], c["index_hadm_id"]))
    pieces: dict[int, list[tuple[pd.Timestamp, str]]] = {}
    counts = []
    for fname, kind in (("discharge.csv.gz", "DS"), ("radiology.csv.gz", "RR")):
        if kind == "DS" and not w.include_prior_discharge:
            continue
        for ch in pd.read_csv(root / fname, chunksize=chunksize, usecols=["subject_id", "hadm_id", "charttime", "text"],
                              parse_dates=["charttime"]):
            ch = ch[ch["subject_id"].isin(adm)]
            if ch.empty:
                continue
            a = ch["subject_id"].map(adm)
            dh = (ch["charttime"] - a).dt.total_seconds() / 3600
            if kind == "DS":
                keep = (dh >= -w.before_h) & (dh < 0) & (ch["hadm_id"] != ch["subject_id"].map(idx_hadm))
            else:
                keep = (dh >= -w.before_h) & (dh <= w.after_h_radiology)
            for r in ch[keep].itertuples():
                txt, cnt = filter_text(r.text, treatment)
                cnt.update({"person_id": r.subject_id, "kind": kind})
                counts.append(cnt)
                pieces.setdefault(r.subject_id, []).append((r.charttime, txt))
    texts = []
    for pid in cohort["person_id"]:
        ps = sorted(pieces.get(pid, []), key=lambda t: t[0])
        texts.append("\n\n".join(t for _, t in ps))
    return texts, pd.DataFrame(counts)


def filter_report(counts: pd.DataFrame, n_cohort: int) -> dict:
    """Aggregates only (safe to print)."""
    if counts.empty:
        return {"patients_with_notes": 0, "coverage": 0.0}
    by = counts.groupby("person_id")
    return {"patients_with_notes": int(by.ngroups), "coverage": float(by.ngroups / max(n_cohort, 1)),
            "notes": int(len(counts)), "notes_by_kind": counts["kind"].value_counts().to_dict(),
            "frac_sentences_dropped_ecg": float(counts["dropped_ecg"].sum() / max(counts["sentences"].sum(), 1)),
            "frac_sentences_dropped_treatment": float(counts["dropped_treatment"].sum() / max(counts["sentences"].sum(), 1)),
            "frac_chars_kept": float(counts["chars_out"].sum() / max(counts["chars_in"].sum(), 1))}


def encode_texts(texts: list[str], model_name: str, *, device: str = "auto", max_tokens: int = 512,
                 batch_size: int = 16, cache: Path | None = None):
    """Frozen local clinical LM -> (n, hidden) mean-pooled embeddings over 512-token chunks.
    Runs entirely on this machine (transformers + torch); empty text -> zeros, available=False."""
    if cache is not None and Path(cache).exists():
        z = np.load(cache)
        return z["emb"], z["available"]
    import torch
    from transformers import AutoModel, AutoTokenizer
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    hid = model.config.hidden_size
    emb = np.zeros((len(texts), hid), dtype=np.float32)
    avail = np.array([bool(t.strip()) for t in texts])
    stride = max_tokens - 2
    with torch.no_grad():
        for i, t in enumerate(texts):
            if not avail[i]:
                continue
            ids = tok(t, add_special_tokens=False)["input_ids"]
            chunks = [ids[s:s + stride] for s in range(0, len(ids), stride)] or [[]]
            vecs = []
            for b in range(0, len(chunks), batch_size):
                batch = [tok.build_inputs_with_special_tokens(cch) for cch in chunks[b:b + batch_size]]
                L = max(len(x) for x in batch)
                inp = torch.tensor([x + [tok.pad_token_id] * (L - len(x)) for x in batch], device=device)
                att = (inp != tok.pad_token_id).long()
                out = model(input_ids=inp, attention_mask=att).last_hidden_state
                vecs.append(((out * att.unsqueeze(-1)).sum(1) / att.sum(1, keepdim=True)).float().cpu().numpy())
            emb[i] = np.concatenate(vecs).mean(0)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, emb=emb, available=avail)
    return emb, avail
