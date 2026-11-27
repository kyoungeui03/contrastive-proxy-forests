"""Shared pieces of the real-data experiments: where data live, the bundle format, label-free base embeddings."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

D_BASE = 64          # base-embedding width, as the synthetic benchmark (BaseEncoderConfig.d_base)


def realdata_root() -> Path:
    """Raw downloads and prepared bundles (data only, never executed, ignored by git):
    $CPF_REALDATA if set, else data/realdata under the repository."""
    if os.environ.get("CPF_REALDATA"):
        return Path(os.environ["CPF_REALDATA"]).expanduser()
    return Path(__file__).resolve().parents[2] / "data" / "realdata"


def bundle_path(name: str) -> Path:
    return realdata_root() / "bundles" / f"{name}.npz"


# ---------------------------------------------------------------------------
# bundle = one npz (arrays) + one json (manifest)
#   pool_*  : Stage-1 rows (never analysed)          ana_*  : analysis rows
#   *_Z, *_W: modality inputs (raw tokens / waveform, or a precomputed base embedding = kind "tabular")
#   *_X     : covariates (pool X may have extra columns, e.g. cancer type; only Stage 1 uses it)
#   ana_A, ana_time, ana_event : real treatment / outcome (benchmark bundles)
#   ana_G__<name> : subgroup labels for effect-heterogeneity checks
# ---------------------------------------------------------------------------
def save_bundle(name: str, arrays: dict, manifest: dict) -> Path:
    p = bundle_path(name)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **arrays)
    manifest = dict(manifest, name=name, arrays={k: [list(v.shape), str(v.dtype)] for k, v in arrays.items()})
    p.with_suffix(".json").write_text(json.dumps(manifest, indent=2, default=str))
    return p


def load_bundle(name_or_path) -> tuple[dict, dict]:
    p = Path(name_or_path)
    if p.suffix != ".npz":
        p = bundle_path(str(name_or_path))
    if not p.exists():
        raise FileNotFoundError(f"bundle {p} not found -- run scripts/realdata/prepare.py first")
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}, json.loads(p.with_suffix(".json").read_text())


# ---------------------------------------------------------------------------
# label-free base encoders (fitted on POOL rows only, then frozen)
# ---------------------------------------------------------------------------
def text_tfidf_raw(texts_pool, texts_all, k: int = 2000) -> np.ndarray:
    """Raw text features: TF-IDF over the k most frequent pool terms, fitted on the pool texts only."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(lowercase=True, stop_words="english", sublinear_tf=True, min_df=5, max_features=int(k),
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9]+\b").fit(texts_pool)
    return vec.transform(texts_all).toarray().astype(np.float32)
