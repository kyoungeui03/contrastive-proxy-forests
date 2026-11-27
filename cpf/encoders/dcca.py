"""Deep CCA (Andrew, Arora, Bilmes & Livescu, ICML 2013): an off-the-shelf NONLINEAR multimodal representation, used as a
representation BASELINE (arm nccsf_dcca), not as part of CPF.

Two MLPs f, g (random initialisation; nothing is warm-started at our CCA solution) map each side's input to d outputs,
trained to maximise the total canonical correlation of (f(E_z), g(E_w)):

    L = - || S_ff^{-1/2} S_fg S_gg^{-1/2} ||_*        S = minibatch covariances (+ r I), as in the original paper

i.e. the sum of all d canonical correlations of the outputs.  Plain DCCA: no X-conditioning, no feature-noise
augmentation.  Large minibatches (the covariance estimates need them; Wang et al. 2015 "On deep multi-view
representation learning" use stochastic DCCA the same way).  Label-free model selection: `val_frac` of the fitting rows
are held out and the epoch with the highest held-out total correlation is kept.  A and Y never enter.
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class DCCAConfig:
    hidden: int = 256
    epochs: int = 100
    batch_size: int = 1024
    lr: float = 1e-3
    weight_decay: float = 1e-5
    reg: float = 1e-3               # ridge on the output covariances (the paper's r1 = r2)
    val_frac: float = 0.2
    patience: int = 15
    device: str = "cpu"
    seed: int = 0


def _mlp(p: int, d: int, hidden: int) -> nn.Module:
    return nn.Sequential(nn.Linear(p, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, d))


def _isqrt_sym(C: torch.Tensor) -> torch.Tensor:
    w, V = torch.linalg.eigh(C)
    return V @ torch.diag(w.clamp_min(1e-8).rsqrt()) @ V.T


def total_correlation(f: torch.Tensor, g: torch.Tensor, reg: float) -> torch.Tensor:
    """Sum of the canonical correlations of the two output blocks (the DCCA objective)."""
    n = f.shape[0]
    f, g = f - f.mean(0), g - g.mean(0)
    eye = torch.eye(f.shape[1], dtype=f.dtype, device=f.device)
    sff = f.T @ f / (n - 1) + reg * eye
    sgg = g.T @ g / (n - 1) + reg * eye
    sfg = f.T @ g / (n - 1)
    T = _isqrt_sym(sff) @ sfg @ _isqrt_sym(sgg)
    return torch.linalg.svdvals(T).sum()


class DeepCCAHead:
    """fit(E_z, E_w) on the fitting rows -> transform(E_z, E_w) -> (Z~, W~) standardised with fitting-row stats."""

    def __init__(self, d: int = 8, cfg: DCCAConfig | None = None):
        self.d, self.cfg = int(d), cfg or DCCAConfig()
        self.device = torch.device(self.cfg.device)
        self.net_z = self.net_w = None
        self.in_mu_z_ = self.in_sd_z_ = self.in_mu_w_ = self.in_sd_w_ = None
        self.mu_z_ = self.sd_z_ = self.mu_w_ = self.sd_w_ = None
        self.history_, self.best_epoch_, self.fit_seconds_, self.val_corr_ = [], None, None, None

    def _t(self, a):
        return torch.as_tensor(np.asarray(a, np.float32), device=self.device)

    def _prep(self, Ez, Ew):
        return ((np.asarray(Ez, np.float32) - self.in_mu_z_) / self.in_sd_z_,
                (np.asarray(Ew, np.float32) - self.in_mu_w_) / self.in_sd_w_)

    @torch.no_grad()
    def _val(self, Ez, Ew, idx):
        self.net_z.eval(); self.net_w.eval()
        return float(total_correlation(self.net_z(Ez[idx]), self.net_w(Ew[idx]), self.cfg.reg))

    def fit(self, Ez, Ew, X=None) -> "DeepCCAHead":
        del X                                       # plain DCCA: no X-conditioning
        c = self.cfg
        t0 = time.time()
        torch.manual_seed(c.seed)
        Ez, Ew = np.asarray(Ez, np.float32), np.asarray(Ew, np.float32)
        self.in_mu_z_, self.in_sd_z_ = Ez.mean(0), Ez.std(0) + 1e-6
        self.in_mu_w_, self.in_sd_w_ = Ew.mean(0), Ew.std(0) + 1e-6
        Ez, Ew = self._prep(Ez, Ew)
        n = len(Ez)
        perm = np.random.default_rng(c.seed).permutation(n)
        n_val = int(round(c.val_frac * n))
        va, tr = torch.as_tensor(perm[:n_val]), torch.as_tensor(perm[n_val:])
        self.net_z = _mlp(Ez.shape[1], self.d, c.hidden).to(self.device)
        self.net_w = _mlp(Ew.shape[1], self.d, c.hidden).to(self.device)
        Ezt, Ewt = self._t(Ez), self._t(Ew)
        params = list(self.net_z.parameters()) + list(self.net_w.parameters())
        opt = torch.optim.Adam(params, lr=c.lr, weight_decay=c.weight_decay)
        best = self._val(Ezt, Ewt, va)
        self.history_ = [{"epoch": 0, "train": None, "val": best}]
        best_state, self.best_epoch_, since = copy.deepcopy((self.net_z.state_dict(), self.net_w.state_dict())), 0, 0
        g = torch.Generator(device="cpu").manual_seed(c.seed)
        bs = int(min(c.batch_size, len(tr)))
        for ep in range(1, c.epochs + 1):
            self.net_z.train(); self.net_w.train()
            order = tr[torch.randperm(len(tr), generator=g)]
            tot, nb = 0.0, 0
            for s in range(0, len(order) - bs + 1, bs):
                idx = order[s:s + bs]
                loss = -total_correlation(self.net_z(Ezt[idx]), self.net_w(Ewt[idx]), c.reg)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                tot += float(loss.detach()); nb += 1
            v = self._val(Ezt, Ewt, va)
            self.history_.append({"epoch": ep, "train": -tot / max(nb, 1), "val": v})
            if v > best + 1e-6:
                best, self.best_epoch_, since = v, ep, 0
                best_state = copy.deepcopy((self.net_z.state_dict(), self.net_w.state_dict()))
            else:
                since += 1
                if since >= c.patience:
                    break
        self.net_z.load_state_dict(best_state[0]); self.net_w.load_state_dict(best_state[1])
        self.val_corr_ = best
        fz, fw = self._embed(Ez, Ew)
        self.mu_z_, self.sd_z_ = fz.mean(0), fz.std(0) + 1e-9
        self.mu_w_, self.sd_w_ = fw.mean(0), fw.std(0) + 1e-9
        self.fit_seconds_ = time.time() - t0
        return self

    @torch.no_grad()
    def _embed(self, Ez, Ew, chunk=4096):
        self.net_z.eval(); self.net_w.eval()
        fz = np.concatenate([self.net_z(self._t(Ez[s:s + chunk])).cpu().numpy() for s in range(0, len(Ez), chunk)])
        fw = np.concatenate([self.net_w(self._t(Ew[s:s + chunk])).cpu().numpy() for s in range(0, len(Ew), chunk)])
        return fz.astype(np.float64), fw.astype(np.float64)

    def transform(self, Ez, Ew):
        if self.net_z is None:
            raise RuntimeError("fit first")
        fz, fw = self._embed(*self._prep(Ez, Ew))
        return ((fz - self.mu_z_) / self.sd_z_).astype(np.float32), ((fw - self.mu_w_) / self.sd_w_).astype(np.float32)

    def describe(self) -> dict:
        return dict(asdict(self.cfg), d=self.d, best_epoch=self.best_epoch_, epochs_run=len(self.history_) - 1,
                    val_total_corr_init=self.history_[0]["val"], val_total_corr_best=self.val_corr_,
                    fit_seconds=self.fit_seconds_)
