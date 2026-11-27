"""Base (frozen) encoders and the generic 8-d projection.

Two-stage design:
    modality --[base encoder, self-supervised, then FROZEN]--> 64-d base embedding
        |-- PCA -> 8-d            : NC-CSF proxies (proximal lane) and covariates (covariate lane)
        |-- CPF head -> 8-d       : CPF / CPF-InfoNCE proxies (contrastive refinement)
Every method therefore starts from the SAME base embedding; only the 64 -> 8 compression
(generic PCA vs causal contrastive head) and the usage (bridge vs covariate) differ.

Base encoders never see X, A or Y.  For synthetic data they are per-modality autoencoders
(reconstruction); for real notes the base is a frozen clinical language model (identity here).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

from .nets import build_decoder, build_encoder
from .scaling import WaveScaler
from .train import resolve_device


@dataclass
class BaseEncoderConfig:
    d_base: int = 64
    epochs: int = 20
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-5
    device: str = "cpu"
    seed: int = 0


class ModalityAutoencoder:
    """kind = tokens | waveform | identity (precomputed embedding, e.g. a frozen text model)."""

    def __init__(self, kind: str, cfg: BaseEncoderConfig, meta: dict | None = None):
        self.kind, self.cfg, self.meta = kind, cfg, dict(meta or {})
        self.device = resolve_device(cfg.device)
        self.enc = self.dec = None
        self.scaler = WaveScaler() if kind == "waveform" else None
        self.mu_ = self.sd_ = None
        self.history_ = []
        self.fit_seconds_ = 0.0

    def _input(self, a):
        if self.kind == "tokens":
            return torch.as_tensor(np.asarray(a, dtype=np.int64), device=self.device)
        return torch.as_tensor(self.scaler.transform(a), device=self.device)

    def fit(self, data) -> "ModalityAutoencoder":
        if self.kind == "identity":
            a = np.asarray(data, np.float32)
            self.mu_, self.sd_ = a.mean(0), a.std(0) + 1e-6
            return self
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        a = np.asarray(data)
        meta = dict(self.meta)
        if self.kind == "tokens":
            meta.setdefault("vocab", int(a.max()) + 1)
            meta.setdefault("seq_len", int(a.shape[1]))
        else:
            self.scaler.fit(a)
            meta.setdefault("in_ch", 1 if a.ndim == 2 else int(a.shape[1]))
            meta.setdefault("length", int(a.shape[-1]))
        self.meta = meta
        self.enc = build_encoder(self.kind, cfg.d_base, **meta).to(self.device)
        self.dec = build_decoder(self.kind, cfg.d_base, **meta).to(self.device)
        X = self._input(a)
        n = len(X)
        params = list(self.enc.parameters()) + list(self.dec.parameters())
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs))
        g = torch.Generator(device="cpu").manual_seed(cfg.seed)
        bs = int(min(cfg.batch_size, n))
        t0 = time.time()
        for ep in range(cfg.epochs):
            perm = torch.randperm(n, generator=g).to(self.device)
            tot, nb = 0.0, 0
            self.enc.train(); self.dec.train()
            for s in range(0, n, bs):
                idx = perm[s:s + bs]
                xb = X[idx]
                out = self.dec(self.enc(xb))
                if self.kind == "tokens":
                    loss = nn.functional.cross_entropy(out.reshape(-1, out.shape[-1]), xb.reshape(-1))
                else:
                    target = xb.unsqueeze(1) if xb.dim() == 2 else xb
                    loss = nn.functional.mse_loss(out, target)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                tot += float(loss.detach()); nb += 1
            sched.step()
            self.history_.append({"epoch": ep + 1, "recon": tot / max(nb, 1)})
        self.fit_seconds_ = time.time() - t0
        e = self._embed_raw(a)
        self.mu_, self.sd_ = e.mean(0), e.std(0) + 1e-6
        return self

    @torch.no_grad()
    def _embed_raw(self, a, chunk=2048):
        if self.kind == "identity":
            return np.asarray(a, np.float32)
        self.enc.eval()
        X = self._input(a)
        return np.concatenate([self.enc(X[s:s + chunk]).cpu().numpy() for s in range(0, len(X), chunk)])

    def transform(self, data) -> np.ndarray:
        if self.mu_ is None:
            raise RuntimeError("fit first")
        return ((self._embed_raw(data) - self.mu_) / self.sd_).astype(np.float32)

    def describe(self) -> dict:
        d = asdict(self.cfg)
        d.update({"kind": self.kind, "fit_seconds": self.fit_seconds_,
                  "final_recon": self.history_[-1]["recon"] if self.history_ else None})
        return d


class PCAProjector:
    """Generic, label-free 64 -> d compression; components standardized with fitting-row std."""

    def __init__(self, d: int = 8):
        self.d = int(d)
        self.mean_ = self.components_ = self.sd_ = None
        self.explained_ = None

    def fit(self, E) -> "PCAProjector":
        E = np.asarray(E, np.float64)
        self.mean_ = E.mean(0)
        _, s, vt = np.linalg.svd(E - self.mean_, full_matrices=False)
        k = min(self.d, vt.shape[0])
        self.components_ = vt[:k]
        proj = (E - self.mean_) @ self.components_.T
        self.sd_ = proj.std(0) + 1e-9
        self.explained_ = float((s[:k] ** 2).sum() / max((s ** 2).sum(), 1e-12))
        return self

    def transform(self, E) -> np.ndarray:
        return (((np.asarray(E, np.float64) - self.mean_) @ self.components_.T) / self.sd_).astype(np.float32)


class PLSProjector:
    """Partial least squares between the two modalities (PLS-SVD; Wegelin 2000), a representation BASELINE (arm
    nccsf_pls): the top-d singular pairs of the centred cross-covariance of (E_z, E_w) -- the directions of largest
    cross-modal COVARIANCE, i.e. CCA without whitening and without X-conditioning.  Label-free like PCA and CCA; outputs
    standardised with fitting-row stats."""

    def __init__(self, d: int = 8):
        self.d = int(d)
        self.a_ = self.b_ = self.mz_ = self.mw_ = self.sz_ = self.sw_ = None
        self.singular_values_ = None

    def fit(self, Ez, Ew, X=None) -> "PLSProjector":
        del X                                     # PLS ignores X (as the off-the-shelf method does)
        Ez, Ew = np.asarray(Ez, np.float64), np.asarray(Ew, np.float64)
        self.mz_, self.mw_ = Ez.mean(0), Ew.mean(0)
        Rz, Rw = Ez - self.mz_, Ew - self.mw_
        u, s, vt = np.linalg.svd(Rz.T @ Rw / len(Rz), full_matrices=False)
        k = min(self.d, len(s))
        self.a_, self.b_ = u[:, :k], vt.T[:, :k]
        self.singular_values_ = s[:k].tolist()
        self.sz_ = (Rz @ self.a_).std(0) + 1e-9
        self.sw_ = (Rw @ self.b_).std(0) + 1e-9
        return self

    def transform(self, Ez, Ew):
        z = ((np.asarray(Ez, np.float64) - self.mz_) @ self.a_) / self.sz_
        w = ((np.asarray(Ew, np.float64) - self.mw_) @ self.b_) / self.sw_
        return z.astype(np.float32), w.astype(np.float32)


class XCondCCAProjector:
    """X-conditional CCA head (closed form, label-free): the d directions of the two base embeddings
    with the largest canonical correlations GIVEN X.

    Residualise both 64-d base embeddings on [1, X] (fitting rows), whiten each, and take the top-d
    singular pairs of the whitened conditional cross-covariance Sigma_{zw|x}.  These are the linear
    directions that maximise the singular values of Sigma_{z~w~|x} -- the relevance quantity of spec
    s5-5 -- and the linear(-Gaussian) limit of the X-conditional contrastive objective.  Outputs are
    LINEAR in the base embedding (the model class of NC-CSF's q bridge and Cox nuisances), and
    variance that only one modality carries (noise, phase, style) is ignored by construction.
    The projections are applied to the raw (not X-residualised) embeddings, as PCA's are."""

    def __init__(self, d: int = 8, ridge: float = 1e-3, xcond: bool = True):
        self.d, self.ridge, self.xcond = int(d), float(ridge), bool(xcond)
        self.a_ = self.b_ = self.mz_ = self.mw_ = self.sz_ = self.sw_ = None
        self.canonical_corr_ = None

    @staticmethod
    def _isqrt(C):
        w, V = np.linalg.eigh(C)
        return V @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-12))) @ V.T

    def fit(self, Ez, Ew, X) -> "XCondCCAProjector":
        Ez, Ew, X = (np.asarray(a, np.float64) for a in (Ez, Ew, X))
        n = len(X)
        # xcond=False (ablation): only centre -- the X-explained co-variation is kept, i.e. plain CCA
        Xa = np.column_stack([np.ones(n), X]) if self.xcond else np.ones((n, 1))
        E = np.column_stack([Ez, Ew])
        R = E - Xa @ np.linalg.lstsq(Xa, E, rcond=None)[0]
        Rz, Rw = R[:, :Ez.shape[1]], R[:, Ez.shape[1]:]
        Czz = Rz.T @ Rz / n + self.ridge * np.eye(Rz.shape[1])
        Cww = Rw.T @ Rw / n + self.ridge * np.eye(Rw.shape[1])
        Kz, Kw = self._isqrt(Czz), self._isqrt(Cww)
        u, s, vt = np.linalg.svd(Kz @ (Rz.T @ Rw / n) @ Kw)
        k = min(self.d, len(s))
        self.a_, self.b_ = Kz @ u[:, :k], Kw @ vt.T[:, :k]
        self.canonical_corr_ = s[:k].tolist()
        self.mz_, self.mw_ = Ez.mean(0), Ew.mean(0)
        self.sz_ = ((Ez - self.mz_) @ self.a_).std(0) + 1e-9
        self.sw_ = ((Ew - self.mw_) @ self.b_).std(0) + 1e-9
        return self

    def transform(self, Ez, Ew):
        z = ((np.asarray(Ez, np.float64) - self.mz_) @ self.a_) / self.sz_
        w = ((np.asarray(Ew, np.float64) - self.mw_) @ self.b_) / self.sw_
        return z.astype(np.float32), w.astype(np.float32)


