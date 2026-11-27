"""Stage-1 contrastive trainer (contrastive heads; the InfoNCE ablation of the paper uses it).

Takes ONLY (Z input, W input, X).  A and Y have no entry point except the explicit `leak_ay`
ablation, which must be switched on in the config (no arm of the paper uses it).

Inputs are scaled with dataset-level statistics estimated on the fitting rows:
  tokens   -- none (embedding lookup)
  waveform -- WaveScaler (channel mean/std pooled over rows and time; keeps amplitude)
  tabular  -- column z-score (heads read base embeddings or frozen text-model embeddings)
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

from .loss import covariate_kernel, spectral_penalty, xcond_barlow, xcond_infonce, xcond_spectral_contrastive
from .nets import build_encoder
from .scaling import WaveScaler


@dataclass
class EncoderConfig:
    d: int = 8
    epochs: int = 40
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-5
    tau: float = 0.1
    # 0.01 = argmax of the label-free criterion sigma_min(Cov(Z~,W~|X)) on held-out rows in the
    # case-1 sweep (scripts/sweep_encoder.py); 0.1 discarded U together with V.
    lambda_spec: float = 0.01
    kernel_kind: str = "knn"       # knn (rank-based, default) | rbf
    kernel_quantile: float = 0.1   # knn: fraction of the batch counted as X-neighbours
    kernel_floor: float = 0.05     # knn: weight of a non-neighbour negative
    xcond: bool = True             # False -> plain InfoNCE (kappa = 1)
    spectral: bool = True          # False -> no spectral penalty
    head_kind: str = "mlp"         # mlp (v1, 3-layer GELU) | linear (one layer) -- heads on base embeddings only
    sim: str = "cosine"            # InfoNCE similarity: cosine (v1) | dot (batch-standardised inner product)
    objective: str = "infonce"     # infonce | scl (X-conditional spectral contrastive) | bt (X-conditional Barlow Twins)
    lambda_off: float = 1.0        # bt: weight of the off-diagonal cross-correlation term
    leak_ay: bool = False          # ablation: encoders ALSO trained to predict A and Y_h
    lambda_leak: float = 1.0
    device: str = "cpu"            # "cpu" | "mps" | "cuda" | "auto"
    seed: int = 0
    z_kind: str = "tokens"
    w_kind: str = "waveform"
    verbose: bool = False


def resolve_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


class _InputScaler:
    """Per-kind input preprocessing fitted on the fitting rows."""

    def __init__(self, kind):
        self.kind = kind
        self.wave = WaveScaler() if kind == "waveform" else None
        self.mu = self.sd = None

    def fit(self, a):
        if self.kind == "waveform":
            self.wave.fit(a)
        elif self.kind == "tabular":
            a = np.asarray(a, np.float32)
            self.mu, self.sd = a.mean(0), a.std(0) + 1e-6
        return self

    def tensor(self, a, device):
        if self.kind == "tokens":
            return torch.as_tensor(np.asarray(a, dtype=np.int64), device=device)
        if self.kind == "waveform":
            return torch.as_tensor(self.wave.transform(a), device=device)
        a = np.asarray(a, np.float32)
        return torch.as_tensor((a - self.mu) / self.sd, device=device)


class ContrastiveProxyLearner:
    """fit(Z, W, X) -> transform(Z, W) -> (Z~, W~) standardized with fitting-row statistics."""

    def __init__(self, cfg: EncoderConfig, *, z_meta: dict | None = None, w_meta: dict | None = None):
        self.cfg = cfg
        self.z_meta = dict(z_meta or {})
        self.w_meta = dict(w_meta or {})
        self.device = resolve_device(cfg.device)
        self.enc_z = self.enc_w = self.leak_heads = None
        self.zs = _InputScaler(cfg.z_kind)
        self.ws = _InputScaler(cfg.w_kind)
        self.history_ = []
        self.mu_z_ = self.sd_z_ = self.mu_w_ = self.sd_w_ = None
        self.fit_seconds_ = None

    @staticmethod
    def _refuse_labels(kwargs):
        bad = [k for k in ("A", "Y", "time", "event", "treatment", "outcome") if k in kwargs]
        if bad:
            raise ValueError(f"Stage 1 must not see treatment or outcome; got {bad}. "
                             "(The only sanctioned exception is the leak_ay ablation via leak_A / leak_Yh.)")

    def _meta(self, kind, meta, data):
        m = dict(meta)
        if kind == "tokens":
            m.setdefault("vocab", int(np.asarray(data).max()) + 1)
            m.setdefault("seq_len", int(np.asarray(data).shape[1]))
        elif kind == "tabular":
            m.setdefault("p", int(np.asarray(data).shape[1]))
        elif kind == "waveform":
            a = np.asarray(data)
            m.setdefault("in_ch", 1 if a.ndim == 2 else int(a.shape[1]))
        return m

    def fit(self, Z, W, X, *, leak_A=None, leak_Yh=None, **kwargs):
        self._refuse_labels(kwargs)
        cfg = self.cfg
        if (leak_A is not None or leak_Yh is not None) and not cfg.leak_ay:
            raise ValueError("leak_A/leak_Yh given but cfg.leak_ay is False -- refusing to look at labels.")
        if cfg.leak_ay and (leak_A is None or leak_Yh is None):
            raise ValueError("leak_ay ablation needs leak_A and leak_Yh for the SAME rows as Z/W/X "
                             "(rows without labels may be passed as NaN).")
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        n = len(X)
        Xn = np.asarray(X, np.float32)
        Xt = torch.as_tensor((Xn - Xn.mean(0)) / (Xn.std(0) + 1e-6), device=self.device)
        self.zs.fit(Z)
        self.ws.fit(W)
        Zt = self.zs.tensor(Z, self.device)
        Wt = self.ws.tensor(W, self.device)
        if cfg.objective not in ("infonce", "scl", "bt"):
            raise ValueError(f"unknown objective {cfg.objective!r}")
        net = lambda kind: "linear" if (cfg.head_kind == "linear" and kind == "tabular") else kind  # noqa: E731
        self.enc_z = build_encoder(net(cfg.z_kind), cfg.d, **self._meta(cfg.z_kind, self.z_meta, Z)).to(self.device)
        self.enc_w = build_encoder(net(cfg.w_kind), cfg.d, **self._meta(cfg.w_kind, self.w_meta, W)).to(self.device)
        params = list(self.enc_z.parameters()) + list(self.enc_w.parameters())
        if cfg.leak_ay:
            self.leak_heads = nn.ModuleDict({"a": nn.Linear(cfg.d, 1), "y": nn.Linear(cfg.d, 1)}).to(self.device)
            params += list(self.leak_heads.parameters())
            At = torch.as_tensor(np.asarray(leak_A, np.float32), device=self.device)
            Yt = torch.as_tensor(np.asarray(leak_Yh, np.float32), device=self.device)
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs))
        g = torch.Generator(device="cpu").manual_seed(cfg.seed)
        bs = int(min(cfg.batch_size, n))
        t0 = time.time()
        for ep in range(cfg.epochs):
            perm = torch.randperm(n, generator=g).to(self.device)
            tot = tot_nce = tot_spec = tot_leak = 0.0
            nb = 0
            self.enc_z.train(); self.enc_w.train()
            # drop the last partial batch: a tiny batch gives a degenerate kNN kernel and an
            # unstable 8x8 SVD; every row is still visited across epochs (fresh permutation).
            for start in range(0, n - bs + 1, bs):
                idx = perm[start:start + bs]
                gz = self.enc_z(Zt[idx])
                hw = self.enc_w(Wt[idx])
                if cfg.objective == "bt":       # X-conditioning by residualising on X inside the loss
                    nce = xcond_barlow(gz, hw, Xt[idx] if cfg.xcond else None, cfg.lambda_off)
                else:                           # X-conditioning by up-weighting X-similar negatives
                    kappa = covariate_kernel(Xt[idx], quantile=cfg.kernel_quantile, kind=cfg.kernel_kind,
                                             floor=cfg.kernel_floor) if cfg.xcond else None
                    nce = (xcond_infonce(gz, hw, kappa, cfg.tau, sim=cfg.sim) if cfg.objective == "infonce"
                           else xcond_spectral_contrastive(gz, hw, kappa))
                loss = nce
                if cfg.spectral and cfg.lambda_spec > 0:
                    pen, _, _ = spectral_penalty(gz, hw, Xt[idx])
                    loss = loss + cfg.lambda_spec * pen
                    tot_spec += float(pen.detach())
                if cfg.leak_ay:
                    a_b, y_b = At[idx], Yt[idx]
                    ma, my = torch.isfinite(a_b), torch.isfinite(y_b)
                    leak = torch.zeros((), device=self.device)
                    if ma.any():
                        leak = leak + nn.functional.binary_cross_entropy_with_logits(self.leak_heads["a"](gz[ma]).squeeze(1), a_b[ma])
                    if my.any():
                        leak = leak + nn.functional.binary_cross_entropy_with_logits(self.leak_heads["y"](hw[my]).squeeze(1), y_b[my])
                    loss = loss + cfg.lambda_leak * leak
                    tot_leak += float(leak.detach())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                tot += float(loss.detach()); tot_nce += float(nce.detach()); nb += 1
            sched.step()
            rec = {"epoch": ep + 1, "loss": tot / max(nb, 1), "nce": tot_nce / max(nb, 1),
                   "spec": tot_spec / max(nb, 1), "leak": tot_leak / max(nb, 1)}
            self.history_.append(rec)
            if cfg.verbose:
                print(f"  [enc] {rec}")
        self.fit_seconds_ = time.time() - t0
        ez, ew = self._embed(Zt, Wt)
        self.mu_z_, self.sd_z_ = ez.mean(0), ez.std(0) + 1e-6
        self.mu_w_, self.sd_w_ = ew.mean(0), ew.std(0) + 1e-6
        return self

    @torch.no_grad()
    def _embed(self, Zt, Wt, chunk=2048):
        self.enc_z.eval(); self.enc_w.eval()
        ez, ew = [], []
        for s in range(0, len(Zt), chunk):
            ez.append(self.enc_z(Zt[s:s + chunk]).cpu().numpy())
            ew.append(self.enc_w(Wt[s:s + chunk]).cpu().numpy())
        return np.concatenate(ez), np.concatenate(ew)

    def transform(self, Z, W):
        if self.enc_z is None:
            raise RuntimeError("fit first")
        ez, ew = self._embed(self.zs.tensor(Z, self.device), self.ws.tensor(W, self.device))
        return (ez - self.mu_z_) / self.sd_z_, (ew - self.mu_w_) / self.sd_w_

    def describe(self) -> dict:
        d = asdict(self.cfg)
        d["fit_seconds"] = self.fit_seconds_
        d["final_loss"] = self.history_[-1]["loss"] if self.history_ else None
        return d
