"""High-dimensional modalities generated from (U, X, V[, P]).

  Z modality : length-64 token sequence (vocab 32)   -- clinical-note stand-in
  W modality : length-500 waveform                    -- ECG stand-in

The latent signal that reaches the modalities is s = u_map(U):
  default        s = U, entered through nonlinear features (tanh, square, sine) and, in the
                 waveform, through amplitude, frequency and landmark position          (= P1-like)
  linear   (M0)  s = U, entered LINEARLY (one smooth basis in Z, one additive shape in W);
                 control scenario in which generic PCA should be enough
  noninjective (M2) s = (U^2 - 1)/sqrt 2 -- every feature is an EVEN function of U, so the sign
                 of U is unrecoverable from either modality (P3 analogue: genuine information loss)
Noise:   gaussian (default) | t3 (M1, heavy-tailed, scaled to the Gaussian's IQR; P2 analogue)
Coarsen: none (default)     | binary (M3: tokens -> 2 symbols, waveform -> 1 bit; P4 analogue)
P (M4):  p_load > 0 adds the prescriber-preference factor to Z ONLY.
Style (S2, S8): style_dim modality-SPECIFIC factors per modality (independent between Z and W and
         of every other variable), entered linearly on smooth bases with per-element variance
         style_ratio x the U-part variance.  The non-shared, high-variance structure of real records
         (ECG lead placement / body habitus / baseline wander; note author / template).  Generic
         variance compression (PCA) spends dimensions on it; shared-information learners should not.
         Drawn from their OWN random streams, so style_dim = 0 reproduces every other setting bit for bit.
Robust family, all off by default and drawn from their own streams; each new channel is scaled
to the U part's per-element variance so scenarios are comparable:
  r_in_z             the Z-only outcome factor R (linear)        q_in_w  the W-only outcome factor Q (linear)
  aw_load            the treatment A written into W (a post-treatment measurement)
  multi              two modalities per group: Z = notes tokens + medication tokens, W = waveform + lab panel

Fixed design rules:
  * X enters both modalities (x_load); V enters both (v_load); nothing downstream of A or T does.
  * per-element SNR = var(U-part) / noise variance, calibrated per modality and dataset.
  * every parameter (bases, token bins, noise sd) is drawn once per dataset and shared by all
    splits; row noise uses the split-keyed stream [seed, split, MOD_ROW_STREAM].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, t as student_t

MOD_PARAM_STREAM = 8_001
# M1 heavy tails: t3 scaled to the Gaussian's INTERQUARTILE width (same bulk, heavier tails).
# Variance-matching (the paper's P2) makes the core NARROWER than the Gaussian; since the Gaussian
# minimizes Fisher information at fixed variance, that noise is EASIER for a nonparametric
# learner reading quantile tokens, i.e. not a stress.  IQR-matching keeps the bulk and adds outliers.
T3_IQR_SCALE = float(norm.ppf(0.75) / student_t.ppf(0.75, 3))
MOD_ROW_STREAM = 8_002
MOD_STYLE_STREAM = 8_003       # style bases + calibration factors (separate: keeps all other draws unchanged)
MOD_STYLE_ROW_STREAM = 8_004   # per-row style factors
MOD_EXTRA_STREAM = 8_005       # robust-family bases / calibration (R, Q, A channels; MULTI modalities)
MOD_MULTI_ROW_STREAM = 8_006   # per-row noise of the MULTI modalities
MOD_MISS_STREAM = 8_007        # missingness masks
U_MAPS = ("default", "linear", "noninjective")


@dataclass(frozen=True)
class ModalityConfig:
    seq_len: int = 64
    vocab: int = 32
    wave_len: int = 500
    snr_z: float = 0.8
    snr_w: float = 0.5
    v_load: float = 1.0
    x_load: float = 0.7
    p_load: float = 0.0
    u_map: str = "default"
    noise: str = "gaussian"
    coarsen: str = "none"
    n_calibration: int = 4000
    style_dim: int = 0             # modality-specific nuisance factors per modality (0 = off)
    style_ratio: float = 0.0       # per-element style variance / U-part variance
    r_in_z: float = 0.0            # robust family (see module docstring)
    q_in_w: float = 0.0
    aw_load: float = 0.0
    multi: bool = False
    med_len: int = 32
    med_vocab: int = 16
    n_labs: int = 12


@dataclass
class ModalityParams:
    cfg: ModalityConfig
    z_cx: np.ndarray
    z_basis_u: np.ndarray     # (3, L)
    z_basis_x: np.ndarray     # (L,)
    z_basis_v: np.ndarray     # (L,)
    z_basis_p: np.ndarray     # (L,)
    z_noise_sd: float
    z_bins: np.ndarray        # (vocab_eff - 1,)
    w_cx: np.ndarray
    w_shape_u: np.ndarray     # (T,)  linear map only
    w_noise_sd: float
    w_threshold: float        # binary coarsening only
    z_basis_s: np.ndarray | None = None   # (style_dim, L)
    w_basis_s: np.ndarray | None = None   # (style_dim, T)
    z_style_sd: float = 0.0
    w_style_sd: float = 0.0
    extra: dict | None = None             # robust-family parameters (None = all off)


def extra_on(mp) -> bool:
    c = mp.cfg
    return bool(c.r_in_z or c.q_in_w or c.aw_load or c.multi)


def style_on(mp) -> bool:
    return mp.cfg.style_dim > 0 and mp.cfg.style_ratio > 0


def latent_signal(U, u_map: str):
    u = np.asarray(U, float)
    if u_map in ("default", "linear"):
        return u
    if u_map == "noninjective":
        return (u ** 2 - 1.0) / np.sqrt(2.0)
    raise ValueError(f"unknown u_map {u_map!r}; expected one of {U_MAPS}")


def u_features(s, u_map: str = "default"):
    """(n, 3) features of the latent signal s that the Z modality reads."""
    s = np.asarray(s, float)
    if u_map == "linear":
        return np.column_stack([s, np.zeros_like(s), np.zeros_like(s)])
    return np.column_stack([np.tanh(s), (s ** 2 - 1.0) / np.sqrt(2.0), np.sin(1.5 * s) / 0.7])


def _noise(rng, sd, shape, kind):
    if kind == "gaussian":
        return rng.normal(scale=sd, size=shape)
    if kind == "t3":
        return sd * T3_IQR_SCALE * rng.standard_t(3, size=shape)
    raise ValueError(f"unknown noise {kind!r}")


def _smooth_bases(L, rng, k):
    t = np.linspace(0, 1, L)
    out = []
    for _ in range(k):
        f = rng.uniform(0.5, 2.5)
        ph = rng.uniform(0, 2 * np.pi)
        b = np.sin(2 * np.pi * f * t + ph) + 0.3 * np.cos(2 * np.pi * (f + 1) * t)
        out.append(b / np.std(b))
    return np.asarray(out)


def _z_extra(mp, R):
    c, e = mp.cfg, mp.extra
    out = 0.0
    if c.r_in_z:
        out = out + c.r_in_z * e["z_sd"] * np.asarray(R, float)[:, None] * e["z_basis_r"][None, :]
    return out


def _w_extra(mp, Q, A, t):
    c, e = mp.cfg, mp.extra
    out = 0.0
    if c.q_in_w:
        out = out + c.q_in_w * e["w_sd"] * np.asarray(Q, float)[:, None] * e["w_basis_q"][None, :]
    if c.aw_load:
        out = out + c.aw_load * e["w_sd"] * (2.0 * np.asarray(A, float) - 1.0)[:, None] * e["w_basis_a"][None, :]
    return out


def _z_signal(U, X, V, P, mp: ModalityParams, S=None):
    c = mp.cfg
    s = latent_signal(U, c.u_map)
    sig_u = u_features(s, c.u_map) @ mp.z_basis_u
    sig_x = c.x_load * (X @ mp.z_cx)[:, None] * mp.z_basis_x[None, :]
    sig_v = c.v_load * np.asarray(V, float)[:, None] * mp.z_basis_v[None, :]
    sig_p = c.p_load * np.asarray(P, float)[:, None] * mp.z_basis_p[None, :]
    full = sig_u + sig_x + sig_v + sig_p
    if S is not None and style_on(mp):
        full = full + mp.z_style_sd * (np.asarray(S, float) @ mp.z_basis_s)
    return sig_u, full


def _w_u_part(s, t, phase, mp: ModalityParams):
    c = mp.cfg
    s = np.asarray(s, float)[:, None]
    if c.u_map == "linear":
        return np.sin(2 * np.pi * 3.0 * t + phase) + s * mp.w_shape_u[None, :]
    amp = 1.0 + 0.6 * np.tanh(s)
    freq = 3.0 + 2.0 / (1.0 + np.exp(-s))
    shift = 0.15 * np.tanh(s)
    return amp * np.sin(2 * np.pi * freq * t + phase) + 0.8 * np.exp(-((t - 0.3 - shift) / 0.05) ** 2)


def _w_signal(U, X, V, mp: ModalityParams, rng, S=None, extra=None):
    c = mp.cfg
    n = len(U)
    t = np.linspace(0, 1, c.wave_len)[None, :]
    phase = rng.uniform(0, 2 * np.pi, size=(n, 1))                       # nuisance, independent of U
    s = latent_signal(U, c.u_map)
    sig = _w_u_part(s, t, phase, mp)
    sig = sig + c.x_load * (X @ mp.w_cx)[:, None] * (t - 0.5)
    sig = sig + c.v_load * np.asarray(V, float)[:, None] * np.exp(-((t - 0.7) / 0.08) ** 2)
    if S is not None and style_on(mp):
        sig = sig + mp.w_style_sd * (np.asarray(S, float) @ mp.w_basis_s)
    if extra is not None:                       # (Q, A) robust-family channels
        sig = sig + _w_extra(mp, *extra, t)
    return sig


def _u_part_var_w(n_cal, rng, mp: ModalityParams):
    """Per-element variance ACROSS subjects of the U-driven part (phase fixed at 0 so the
    nuisance phase does not count as signal), averaged over positions."""
    t = np.linspace(0, 1, mp.cfg.wave_len)[None, :]
    s = latent_signal(rng.normal(size=n_cal), mp.cfg.u_map)
    sig = _w_u_part(s, t, 0.0, mp)
    return float(np.mean(np.var(sig, axis=0)))


def draw_modality_params(cfg: ModalityConfig, p_x: int, seed: int) -> ModalityParams:
    if cfg.u_map not in U_MAPS:
        raise ValueError(cfg.u_map)
    if cfg.coarsen not in ("none", "binary"):
        raise ValueError(cfg.coarsen)
    rng = np.random.default_rng([int(seed), MOD_PARAM_STREAM])
    z_cx = rng.normal(size=p_x) / np.sqrt(p_x)
    w_cx = rng.normal(size=p_x) / np.sqrt(p_x)
    bases = _smooth_bases(cfg.seq_len, rng, 6)
    w_shape = _smooth_bases(cfg.wave_len, rng, 1)[0]
    mp = ModalityParams(cfg, z_cx, bases[:3], bases[3], bases[4], bases[5], 1.0, np.zeros(0), w_cx, w_shape, 1.0, 0.0)
    nc = int(cfg.n_calibration)
    Uc, Xc, Vc, Pc = rng.normal(size=nc), rng.normal(size=(nc, p_x)), rng.normal(size=nc), rng.normal(size=nc)
    # Variance of the U-part over (rows, positions) from the moments of f(U) on a LARGE U-only draw:
    # under the non-injective map f involves U^4 (variance needs U^8), so 4,000 draws were too noisy.
    fu = u_features(latent_signal(rng.normal(size=400_000), cfg.u_map), cfg.u_map)
    mu, m2 = fu.mean(0), (fu.T @ fu) / len(fu)
    pos_mean = mu @ mp.z_basis_u                                          # (L,)
    pos_second = np.einsum('kl,km,ml->l', mp.z_basis_u, m2, mp.z_basis_u)  # (L,)
    var_u = float(pos_second.mean() - pos_mean.mean() ** 2)
    mp.z_noise_sd = float(np.sqrt(var_u / max(cfg.snr_z, 1e-9)))
    var_u_w = _u_part_var_w(nc, rng, mp)
    mp.w_noise_sd = float(np.sqrt(var_u_w / max(cfg.snr_w, 1e-9)))
    Szc = Swc = None
    if cfg.style_dim > 0 and cfg.style_ratio > 0:
        srng = np.random.default_rng([int(seed), MOD_STYLE_STREAM])
        k = int(cfg.style_dim)
        mp.z_basis_s = _smooth_bases(cfg.seq_len, srng, k)
        mp.w_basis_s = _smooth_bases(cfg.wave_len, srng, k)
        # unit-sd bases and k iid N(0,1) factors -> per-element variance ~ k * sd^2
        mp.z_style_sd = float(np.sqrt(cfg.style_ratio * var_u / k))
        mp.w_style_sd = float(np.sqrt(cfg.style_ratio * var_u_w / k))
        Szc, Swc = srng.normal(size=(nc, k)), srng.normal(size=(nc, k))
    Zx = Wx = None
    if cfg.r_in_z or cfg.q_in_w or cfg.aw_load or cfg.multi:
        erng = np.random.default_rng([int(seed), MOD_EXTRA_STREAM])
        e = {"z_sd": float(np.sqrt(var_u)), "w_sd": float(np.sqrt(var_u_w)),
             "z_basis_r": _smooth_bases(cfg.seq_len, erng, 1)[0],
             "w_basis_q": _smooth_bases(cfg.wave_len, erng, 1)[0], "w_basis_a": _smooth_bases(cfg.wave_len, erng, 1)[0]}
        if cfg.multi:
            fu_c = u_features(latent_signal(erng.normal(size=20000), cfg.u_map), cfg.u_map)
            e["lab_B"] = erng.normal(size=(3, cfg.n_labs)) / np.sqrt(3.0)
            e["lab_cx"] = erng.normal(size=(p_x, cfg.n_labs)) / np.sqrt(p_x)
            e["lab_bv"] = erng.normal(size=cfg.n_labs)
            e["lab_noise_sd"] = float(np.sqrt(np.mean(np.var(fu_c @ e["lab_B"], axis=0)) / max(cfg.snr_w, 1e-9)))
            mb = _smooth_bases(cfg.med_len, erng, 5)
            e["med_basis_u"], e["med_basis_x"], e["med_basis_v"] = mb[:3], mb[3], mb[4]
            e["med_cx"] = erng.normal(size=p_x) / np.sqrt(p_x)
            e["med_noise_sd"] = float(np.sqrt(np.mean(np.var(fu_c @ e["med_basis_u"], axis=0)) / max(cfg.snr_z, 1e-9)))
            mc = _med_signal(Uc, Xc, Vc, e, cfg) + erng.normal(scale=e["med_noise_sd"], size=(nc, cfg.med_len))
            e["med_bins"] = np.quantile(mc.ravel(), np.linspace(0, 1, cfg.med_vocab + 1)[1:-1])
        mp.extra = e
        Rc_, Qc_, Ac_ = erng.normal(size=nc), erng.normal(size=nc), erng.binomial(1, 0.5, nc)
        Zx = _z_extra(mp, Rc_)
        Wx = (Qc_, Ac_)
    # token bins: global quantiles of the NOISY continuous Z signal on the calibration draw
    _, zfull = _z_signal(Uc, Xc, Vc, Pc, mp, Szc)
    if Zx is not None:
        zfull = zfull + Zx
    zc = zfull + _noise(rng, mp.z_noise_sd, zfull.shape, cfg.noise)
    vocab_eff = 2 if cfg.coarsen == "binary" else cfg.vocab
    mp.z_bins = np.quantile(zc.ravel(), np.linspace(0, 1, vocab_eff + 1)[1:-1])
    if cfg.coarsen == "binary":
        wc = _w_signal(Uc, Xc, Vc, mp, rng, Swc, Wx) + _noise(rng, mp.w_noise_sd, (nc, cfg.wave_len), cfg.noise)
        mp.w_threshold = float(np.median(wc))
    return mp


def _med_signal(U, X, V, e, cfg):
    s = latent_signal(U, cfg.u_map)
    return (u_features(s, cfg.u_map) @ e["med_basis_u"] + cfg.x_load * (X @ e["med_cx"])[:, None] * e["med_basis_x"][None, :]
            + cfg.v_load * np.asarray(V, float)[:, None] * e["med_basis_v"][None, :])


def missing_mask(n: int, rate: float, seed: int, split: int) -> np.ndarray:
    """True = observed.  MCAR, own stream (MISS scenario)."""
    return np.random.default_rng([int(seed), int(split), MOD_MISS_STREAM]).random(int(n)) >= float(rate)


def vocab_size(mp: ModalityParams) -> int:
    return 2 if mp.cfg.coarsen == "binary" else int(mp.cfg.vocab)


def generate_modalities(U, X, V, mp: ModalityParams, seed: int, split: int = 0, P=None, R=None, Q=None, A=None):
    """Returns (tokens int64 (n, seq_len), waveform float32 (n, wave_len)); with cfg.multi:
    ((notes tokens, medication tokens), (waveform, lab panel float32 (n, n_labs)))."""
    rng = np.random.default_rng([int(seed), int(split), MOD_ROW_STREAM])
    n = len(U)
    P = np.zeros(n) if P is None else np.asarray(P, float)
    if mp.cfg.p_load != 0.0 and not np.any(P):
        raise ValueError("p_load > 0 needs the P factor")
    Sz = Sw = None
    if style_on(mp):
        srow = np.random.default_rng([int(seed), int(split), MOD_STYLE_ROW_STREAM])
        Sz, Sw = srow.normal(size=(n, mp.cfg.style_dim)), srow.normal(size=(n, mp.cfg.style_dim))
    _, zs = _z_signal(U, X, V, P, mp, Sz)
    wx = None
    if mp.extra is not None:
        zs = zs + _z_extra(mp, R)
        wx = (Q, A)
    zs = zs + _noise(rng, mp.z_noise_sd, zs.shape, mp.cfg.noise)
    tokens = np.digitize(zs, mp.z_bins).astype(np.int64)
    wave = _w_signal(U, X, V, mp, rng, Sw, wx) + _noise(rng, mp.w_noise_sd, (n, mp.cfg.wave_len), mp.cfg.noise)
    if mp.cfg.coarsen == "binary":
        wave = (wave > mp.w_threshold).astype(np.float32)
    if not mp.cfg.multi:
        return tokens, wave.astype(np.float32)
    c, e = mp.cfg, mp.extra
    mrng = np.random.default_rng([int(seed), int(split), MOD_MULTI_ROW_STREAM])
    meds = np.digitize(_med_signal(U, X, V, e, c) + mrng.normal(scale=e["med_noise_sd"], size=(n, c.med_len)),
                       e["med_bins"]).astype(np.int64)
    s = latent_signal(U, c.u_map)
    labs = (u_features(s, c.u_map) @ e["lab_B"] + c.x_load * (X @ e["lab_cx"]) + c.v_load * np.asarray(V, float)[:, None] * e["lab_bv"][None, :]
            + mrng.normal(scale=e["lab_noise_sd"], size=(n, c.n_labs)))
    return (tokens, meds), (wave.astype(np.float32), labs.astype(np.float32))
