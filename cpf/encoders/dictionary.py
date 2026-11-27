"""Raw-input dictionaries for Stage 1 (`RepConfig.inputs = "raw"`, the setting of the paper).

A frozen base embedding is fitted to REPRODUCE its modality, so it keeps the high-variance content and can drop a
weak signal that the other modality shares (noisy notes: ridge R^2 of U from the 64-d token embedding ~0, from the
raw tokens ~.3).  "Align before compress": each modality enters Stage 1 as its base embedding (the summary)
CONCATENATED with generic raw-level features of its type, and the cross-modal projection (CCA, PCA, heads) is
learned on that dictionary.

    tokens    position x token one-hot (columns with fewer than `min_count` occurrences, or absences, in the
              fitting rows are dropped -- the min_df rule of text mining)
    waveform  log(1 + |FFT|) of the mean-centred signal on a `pad`-times zero-padded grid, bins 1..B: phase
              invariant (the time shift of a recording carries no information) -- amplitude and rhythm are kept
    tabular   the bundle's raw matrix when one is supplied (`extra`, e.g. the TF-IDF terms of clinical notes);
    identity  otherwise the summary alone

Every column is z-scored with fitting-row statistics (observed rows only on a side with missing modalities).
The spectral bandwidth B and the CCA ridge are chosen LABEL-FREE, once per dataset, by the held-out (val_frac of the
fitting rows) sum of the d canonical correlations of the X-conditional CCA between the two sides -- the method's
own objective (Theorem 3) out of sample.  A, T and the outcome never enter.  The same dictionary is then the input of
EVERY representation of the dataset (PCA for NC-CSF / the covariate baselines, CCA, the contrastive heads), so all
arms see the same raw inputs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RawInputConfig:
    bands: tuple = (12, 24, 32, 48, 96, 200)     # spectral bandwidth grid (bins of the padded spectrum)
    pad: int = 4                                 # zero-padding factor of the FFT
    min_count: int = 5                           # token columns: minimum occurrences AND absences in the fitting rows
    ridges: tuple = (1e-3, 1e-2, 1e-1, 1.0)      # CCA ridge grid (z-scored columns)
    val_frac: float = 0.2                        # held-out share of the fitting rows for the selection


def token_onehot(tokens, vocab: int) -> np.ndarray:
    """(n, L) integer tokens -> (n, L * vocab) float32 indicators; column l * vocab + v = [token at l == v]."""
    t = np.asarray(tokens, np.int64)
    n, L = t.shape
    if t.min() < 0 or t.max() >= vocab:
        raise ValueError(f"token ids outside [0, {vocab})")
    out = np.zeros((n, L * vocab), np.float32)
    out[np.arange(n)[:, None], np.arange(L)[None, :] * vocab + t] = 1.0
    return out


def log_spectrum(wave, n_bins: int, pad: int) -> np.ndarray:
    """log(1 + |rFFT|) of each mean-centred row on a pad x zero-padded grid, bins 1..n_bins (DC dropped).
    A (n, channels, L) array is handled channel by channel and concatenated."""
    w = np.nan_to_num(np.asarray(wave, np.float64))
    if w.ndim == 3:
        return np.concatenate([log_spectrum(w[:, c], n_bins, pad) for c in range(w.shape[1])], axis=1)
    L = w.shape[1]
    spec = np.abs(np.fft.rfft(w - w.mean(1, keepdims=True), n=pad * L, axis=1))[:, 1:n_bins + 1]
    return np.log1p(spec).astype(np.float32)


def _isqrt(C):
    w, V = np.linalg.eigh(C)
    return V @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-12))) @ V.T


class _Block:
    """One modality's dictionary block: [base embedding | raw features of its kind]; band[j] = spectral bin of
    column j (0 = always kept)."""

    def __init__(self, kind: str, meta: dict, cfg: RawInputConfig):
        self.kind, self.meta, self.cfg = kind, dict(meta or {}), cfg

    def raw(self, data, extra=None) -> tuple[np.ndarray, np.ndarray]:
        if self.kind == "tokens":
            f = token_onehot(data, int(self.vocab_))
            return f, np.zeros(f.shape[1], int)
        if self.kind == "waveform":
            bmax = max(self.cfg.bands)
            f = log_spectrum(data, bmax, self.cfg.pad)
            ch = f.shape[1] // bmax
            return f, np.tile(np.arange(1, bmax + 1), ch)
        if extra is not None:                                     # tabular / identity with a supplied raw matrix
            f = np.nan_to_num(np.asarray(extra, np.float32))
            return f, np.zeros(f.shape[1], int)
        return np.zeros((len(data), 0), np.float32), np.zeros(0, int)

    def fit(self, base, data, extra=None, rows=None):
        if self.kind == "tokens":
            self.vocab_ = int(self.meta.get("vocab") or int(np.asarray(data).max()) + 1)
        r, band = self.raw(data, extra)
        F = np.column_stack([np.asarray(base, np.float32), r])
        band = np.concatenate([np.zeros(np.asarray(base).shape[1], int), band])
        Fo = F if rows is None else F[rows]
        sd = Fo.std(0)
        keep = sd > 1e-6
        if self.kind == "tokens":                                 # min_df rule on the indicator columns only
            nb = np.asarray(base).shape[1]
            cnt = Fo[:, nb:].sum(0)
            ok = (cnt >= self.cfg.min_count) & (len(Fo) - cnt >= self.cfg.min_count)
            keep[nb:] &= ok
        self.keep_ = keep
        self.mu_, self.sd_ = Fo.mean(0)[keep], sd[keep]
        self.band_ = band[keep]
        return self

    def transform(self, base, data, extra=None) -> np.ndarray:
        r, _ = self.raw(data, extra)
        F = np.column_stack([np.asarray(base, np.float32), r])[:, self.keep_]
        return ((F - self.mu_) / self.sd_).astype(np.float32)


class RawDictionary:
    """Per-side dictionaries for a modality GROUP (one _Block per modality, concatenated), with the label-free
    selection of the spectral bandwidth and the CCA ridge.  After fit: band_ (None when no waveform is present),
    ridge_, scores_ {(B, ridge): held-out sum of canonical correlations}, dims_ (columns per side at band_)."""

    def __init__(self, cfg: RawInputConfig, d: int = 8, seed: int = 0):
        self.cfg, self.d, self.seed = cfg, int(d), int(seed)

    def fit(self, base_z, base_w, raw_z, raw_w, X, z_kinds, w_kinds, z_metas, w_metas,
            extra_z=None, extra_w=None, w_obs=None) -> "RawDictionary":
        """base_* / raw_* : lists (one entry per modality of the group) for the FITTING rows; extra_* : list of raw
        matrices or None per modality (tabular raw inputs); w_obs : bool mask of rows where W is observed."""
        ez = extra_z or [None] * len(raw_z)
        ew = extra_w or [None] * len(raw_w)
        rows = None if w_obs is None else np.asarray(w_obs, bool)
        self.bz_ = [_Block(k, m, self.cfg).fit(b, r, e) for k, m, b, r, e in zip(z_kinds, z_metas, base_z, raw_z, ez)]
        self.bw_ = [_Block(k, m, self.cfg).fit(b, r, e, rows=rows) for k, m, b, r, e in zip(w_kinds, w_metas, base_w, raw_w, ew)]
        Dz = np.column_stack([blk.transform(b, r, e) for blk, b, r, e in zip(self.bz_, base_z, raw_z, ez)])
        Dw = np.column_stack([blk.transform(b, r, e) for blk, b, r, e in zip(self.bw_, base_w, raw_w, ew)])
        band_z = np.concatenate([blk.band_ for blk in self.bz_])
        band_w = np.concatenate([blk.band_ for blk in self.bw_])
        X = np.asarray(X, np.float64)
        if rows is not None:                                      # the CCA uses rows where both sides are observed
            Dz, Dw, X = Dz[rows], Dw[rows], X[rows]
        spectral = bool((band_z > 0).any() or (band_w > 0).any())
        bands = tuple(int(b) for b in self.cfg.bands) if spectral else (0,)
        self.scores_ = self._select(Dz.astype(np.float64), Dw.astype(np.float64), X, band_z, band_w, bands)
        self.band_, self.ridge_ = max(self.scores_, key=self.scores_.get)
        if not spectral:
            self.band_ = None
        self.dims_ = (int((band_z <= (self.band_ or 0)).sum()), int((band_w <= (self.band_ or 0)).sum()))
        return self

    def _select(self, Dz, Dw, X, band_z, band_w, bands):
        """Exactly XCondCCAProjector (ridge on the residual covariances, projections of the uncentred-by-X rows)
        fitted on the training part and scored on the held-out part, for every (B, ridge) on the grid.  Columns of a
        smaller B are a subset of the largest one's, so the covariances are computed once."""
        n = len(X)
        perm = np.random.default_rng([self.seed, 6_161]).permutation(n)
        n_va = int(round(self.cfg.val_frac * n))
        va, tr = perm[:n_va], perm[n_va:]
        Xa = np.column_stack([np.ones(len(tr)), X[tr]])
        E = np.column_stack([Dz[tr], Dw[tr]])
        R = E - Xa @ np.linalg.lstsq(Xa, E, rcond=None)[0]
        pz = Dz.shape[1]
        Rz, Rw = R[:, :pz], R[:, pz:]
        m = len(tr)
        Szz, Sww, Szw = Rz.T @ Rz / m, Rw.T @ Rw / m, Rz.T @ Rw / m
        mz, mw = Dz[tr].mean(0), Dw[tr].mean(0)
        cache, scores = {}, {}
        for B in bands:
            iz, iw = band_z <= B, band_w <= B
            for lam in self.cfg.ridges:
                kz = ("z", int(iz.sum()), lam)
                kw = ("w", int(iw.sum()), lam)
                if kz not in cache:
                    cache[kz] = _isqrt(Szz[np.ix_(iz, iz)] + lam * np.eye(int(iz.sum())))
                if kw not in cache:
                    cache[kw] = _isqrt(Sww[np.ix_(iw, iw)] + lam * np.eye(int(iw.sum())))
                Kz, Kw = cache[kz], cache[kw]
                u, _, vt = np.linalg.svd(Kz @ Szw[np.ix_(iz, iw)] @ Kw)
                k = min(self.d, u.shape[1], vt.shape[0])
                a, b = Kz @ u[:, :k], Kw @ vt.T[:, :k]
                fz, fw = (Dz[va][:, iz] - mz[iz]) @ a, (Dw[va][:, iw] - mw[iw]) @ b
                fz, fw = fz - fz.mean(0), fw - fw.mean(0)
                corr = (fz * fw).sum(0) / np.sqrt((fz ** 2).sum(0) * (fw ** 2).sum(0) + 1e-300)
                scores[(int(B), float(lam))] = float(corr.sum())
        return scores

    def transform(self, base_z, base_w, raw_z, raw_w, extra_z=None, extra_w=None):
        ez = extra_z or [None] * len(raw_z)
        ew = extra_w or [None] * len(raw_w)
        Dz = np.column_stack([blk.transform(b, r, e) for blk, b, r, e in zip(self.bz_, base_z, raw_z, ez)])
        Dw = np.column_stack([blk.transform(b, r, e) for blk, b, r, e in zip(self.bw_, base_w, raw_w, ew)])
        B = self.band_ or 0
        band_z = np.concatenate([blk.band_ for blk in self.bz_])
        band_w = np.concatenate([blk.band_ for blk in self.bw_])
        return Dz[:, band_z <= B], Dw[:, band_w <= B]

    def describe(self) -> dict:
        best = (self.band_ or 0, self.ridge_)
        return {"band": self.band_, "ridge": self.ridge_, "dims": list(self.dims_),
                "heldout_score": self.scores_[best],
                "scores": {f"B{b}_r{r:g}": s for (b, r), s in self.scores_.items()},
                "blocks_z": [b.kind for b in self.bz_], "blocks_w": [b.kind for b in self.bw_]}
