"""Dataset-level input scaling for waveforms (replaces per-record z-scoring).

Channel mean / std are estimated once on the FITTING rows (pooled over rows and time) and then
applied unchanged to every split, so absolute amplitude differences between records survive.
"""
from __future__ import annotations

import numpy as np


class WaveScaler:
    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, wave) -> "WaveScaler":
        w = np.asarray(wave, dtype=np.float32)
        w3 = w[:, None, :] if w.ndim == 2 else w
        self.mean_ = w3.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
        self.std_ = (w3.std(axis=(0, 2), dtype=np.float64) + 1e-6).astype(np.float32)
        return self

    def transform(self, wave) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("fit first")
        w = np.asarray(wave, dtype=np.float32)
        if w.ndim == 2:
            return (w - self.mean_[0]) / self.std_[0]
        return (w - self.mean_[None, :, None]) / self.std_[None, :, None]
