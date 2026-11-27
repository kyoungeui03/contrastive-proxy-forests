"""Build every learned proxy representation for one dataset.

    raw Z modality --base(Z)--> E_z (64)        raw W modality --base(W)--> E_w (64)
    inputs = embed : every representation reads the base embeddings
    inputs = raw   : every representation reads the per-modality DICTIONARY [base embedding | raw-level features]
                     (cpf.encoders.dictionary: token one-hot, phase-invariant waveform spectrum with a label-free
                     bandwidth, a bundle's raw tabular matrix); the CCA ridge is chosen with the bandwidth

    cca     : X-conditional ridge CCA head (closed form, linear): the top-d canonical directions of the inputs given
              X, the exact minimiser of the linear X-conditional spectral contrastive loss (CPF, arm cpf_cca)
    cca_nox : the same without X-residualisation (plain CCA; ablation of the X-conditioning)
    infonce : a contrastive head trained with InfoNCE on the same inputs (ablation of the closed form)
    pca     : PCA of each modality (generic compression; NC-CSF and the covariate baselines)
    pls     : partial least squares between the modalities (largest cross-covariance, no whitening, no X)
    dcca    : Deep CCA (Andrew et al. 2013), two MLPs maximising the total canonical correlation
    embed   : the base embeddings themselves (no compression)
    dict    : the full raw-input dictionary itself (inputs = raw only; thousands of columns)

All fitting uses the FITTING rows only (the unlabeled pool, plus the training rows when Stage 1 is fitted on both);
held-out rows are only transformed.  No representation ever receives A or Y.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .encoders.base import BaseEncoderConfig, ModalityAutoencoder, PCAProjector, PLSProjector, XCondCCAProjector
from .encoders.dcca import DCCAConfig, DeepCCAHead
from .encoders.dictionary import RawDictionary, RawInputConfig
from .encoders.train import ContrastiveProxyLearner, EncoderConfig

HEAD_VARIANTS = {"infonce": {"xcond": False}}      # contrastive head of the InfoNCE ablation (cpf.encoders.train)
BASELINE_REPS = {"pls", "dcca", "embed", "dict"}
BASED = {"pca", "cca", "cca_nox", *HEAD_VARIANTS, *BASELINE_REPS}
ALL_REPS = BASED


@dataclass
class RepConfig:
    base: BaseEncoderConfig = field(default_factory=BaseEncoderConfig)
    head: EncoderConfig = field(default_factory=lambda: EncoderConfig(epochs=60))
    d: int = 8
    inputs: str = "embed"                                              # embed | raw (module docstring)
    raw: RawInputConfig = field(default_factory=RawInputConfig)        # the raw-input dictionary (inputs = raw)
    dcca: DCCAConfig = field(default_factory=DCCAConfig)               # Deep CCA baseline (rep dcca)


def _as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def build_representations(needed, fit: dict, splits: dict, cfg: RepConfig, *, z_kind, w_kind,
                          z_meta=None, w_meta=None,
                          seed: int = 0, log=None, w_mask: dict | None = None, extra_raw: dict | None = None):
    """needed  : iterable of representation names (subset of ALL_REPS)
    fit     : {"Z": raw Z, "W": raw W, "X": X} for the fitting rows.  Z / W may be a LIST of modalities
              (a modality GROUP, scenario MULTI); each gets its own frozen base encoder and the group's
              embedding is their concatenation.
    splits  : {split_name: (raw Z, raw W)} to transform (e.g. "train", "test"); same list convention
    z_kind / w_kind, z_meta / w_meta : one value per modality of the group (or a single value)
    w_mask  : {"fit": bool, split: bool} -- True where W is OBSERVED (scenario MISS).  Every W-side fit uses
              observed rows only (CCA / heads use rows where both sides are observed); in every output the
              missing rows get W~ = 0 and one extra missing-indicator column is appended to W~.
    extra_raw : inputs = raw only -- {"fit": (Z list, W list), split: (Z list, W list)} of raw tabular matrices aligned
              with the modalities (None where a modality has none), e.g. TF-IDF terms / gene expression of a bundle.
    Returns (reps, info): reps[name][split] = (Z~, W~); info[name] = provenance dict.
    reps['_base'] holds the frozen base embeddings for diagnostics only."""
    needed = set(needed)
    unknown = needed - ALL_REPS
    if unknown:
        raise KeyError(f"unknown representations {sorted(unknown)}")
    log = log or (lambda m: None)
    zk, wk = _as_list(z_kind), _as_list(w_kind)
    zm = _as_list(z_meta) if z_meta is not None else [{}] * len(zk)
    wm = _as_list(w_meta) if w_meta is not None else [{}] * len(wk)
    fz, fw = _as_list(fit["Z"]), _as_list(fit["W"])
    sp = {s: (_as_list(z), _as_list(w)) for s, (z, w) in splits.items()}
    fm = None if w_mask is None else np.asarray(w_mask["fit"], bool)
    if len(fz) != len(zk) or len(fw) != len(wk):
        raise ValueError("one kind per modality is required")
    if cfg.inputs not in ("embed", "raw"):
        raise ValueError(f"unknown inputs {cfg.inputs!r}; expected embed | raw")
    if "dict" in needed and cfg.inputs != "raw":
        raise ValueError("rep 'dict' (the full raw-input dictionary) needs inputs = raw")
    reps, info = {}, {}
    base_e = {}
    if needed & BASED:
        kind = lambda k: k if k != "tabular" else "identity"                                    # noqa: E731
        # seeds: modality j of Z -> seed + 2j, of W -> seed + 1 + 2j (j = 0 reproduces the one-modality runs)
        bz = [ModalityAutoencoder(kind(k), replace(cfg.base, seed=seed + 2 * j), m) for j, (k, m) in enumerate(zip(zk, zm))]
        bw = [ModalityAutoencoder(kind(k), replace(cfg.base, seed=seed + 1 + 2 * j), m) for j, (k, m) in enumerate(zip(wk, wm))]
        for enc, data in zip(bz, fz):
            enc.fit(data)
        for enc, data in zip(bw, fw):
            enc.fit(data if fm is None else np.asarray(data)[fm])
        join = lambda parts: parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)        # noqa: E731
        parts = lambda zs, ws: ([e.transform(d) for e, d in zip(bz, zs)], [e.transform(d) for e, d in zip(bw, ws)])  # noqa: E731
        base_p = {"fit": parts(fz, fw)}
        for s, (zr, wr) in sp.items():
            base_p[s] = parts(zr, wr)
        base_e = {s: (join(pz_), join(pw_)) for s, (pz_, pw_) in base_p.items()}
        reps["_base"] = {s: base_e[s] for s in splits}        # diagnostics only (64-d), never an arm input
        info["base"] = {"z": bz[0].describe(), "w": bw[0].describe(), "d_base_z": int(base_e["fit"][0].shape[1]),
                        "d_base_w": int(base_e["fit"][1].shape[1]), "z_kinds": zk, "w_kinds": wk}
        log(f"    base encoders: z {sum(e.fit_seconds_ for e in bz):.0f}s, w {sum(e.fit_seconds_ for e in bw):.0f}s")
    obs = (lambda a: a) if fm is None else (lambda a: np.asarray(a)[fm])                          # noqa: E731
    # inp = what every representation below reads: the base embeddings (embed) or the raw-input dictionary (raw)
    inp, ridge = base_e, 1e-3                                    # 1e-3 = the XCondCCAProjector default (embed runs)
    if cfg.inputs == "raw" and needed & BASED:
        ex = extra_raw or {}
        exf = ex.get("fit", (None, None))
        dic = RawDictionary(cfg.raw, d=cfg.d, seed=seed).fit(base_p["fit"][0], base_p["fit"][1], fz, fw, fit["X"],
                                                             zk, wk, zm, wm, extra_z=exf[0], extra_w=exf[1], w_obs=fm)
        inp = {"fit": dic.transform(*base_p["fit"], fz, fw, *exf)}
        for s, (zr, wr) in sp.items():
            inp[s] = dic.transform(*base_p[s], zr, wr, *ex.get(s, (None, None)))
        ridge = float(dic.ridge_)
        info["dictionary"] = dic.describe()
        log(f"    dictionary: band {dic.band_}, ridge {ridge:g}, dims z {dic.dims_[0]} / w {dic.dims_[1]}")
    if "embed" in needed:                                      # the base embeddings, uncompressed
        reps["embed"] = {s: base_e[s] for s in splits}
        info["embed"] = {"dims": [int(base_e["fit"][0].shape[1]), int(base_e["fit"][1].shape[1])]}
    if "dict" in needed:                                       # the full dictionary, uncompressed (inputs = raw)
        reps["dict"] = {s: inp[s] for s in splits}
        info["dict"] = {"dims": [int(inp["fit"][0].shape[1]), int(inp["fit"][1].shape[1])]}
    if "pls" in needed:
        pls = PLSProjector(cfg.d).fit(obs(inp["fit"][0]), obs(inp["fit"][1]))
        reps["pls"] = {s: pls.transform(*inp[s]) for s in splits}
        info["pls"] = {"singular_values": pls.singular_values_}
    if "dcca" in needed:
        dc = DeepCCAHead(cfg.d, replace(cfg.dcca, seed=seed)).fit(obs(inp["fit"][0]), obs(inp["fit"][1]))
        reps["dcca"] = {s: dc.transform(*inp[s]) for s in splits}
        info["dcca"] = dc.describe()
        log(f"    dcca: {dc.fit_seconds_:.0f}s, best epoch {dc.best_epoch_}, held-out total corr {dc.val_corr_:.3f}")
    if "pca" in needed:
        pz, pw = PCAProjector(cfg.d).fit(inp["fit"][0]), PCAProjector(cfg.d).fit(obs(inp["fit"][1]))
        reps["pca"] = {s: (pz.transform(inp[s][0]), pw.transform(inp[s][1])) for s in splits}
        info["pca"] = {"explained_z": pz.explained_, "explained_w": pw.explained_}
    for name, xcond in (("cca", True), ("cca_nox", False)):      # cca_nox = the X-conditioning ablation
        if name in needed:
            cca = XCondCCAProjector(cfg.d, ridge=ridge, xcond=xcond).fit(obs(inp["fit"][0]), obs(inp["fit"][1]), obs(fit["X"]))
            reps[name] = {s: cca.transform(*inp[s]) for s in splits}
            info[name] = {"canonical_corr": cca.canonical_corr_, "xcond": xcond}
    for name, overrides in HEAD_VARIANTS.items():
        if name not in needed:
            continue
        hcfg = replace(cfg.head, d=cfg.d, z_kind="tabular", w_kind="tabular", seed=seed, **overrides)
        learner = ContrastiveProxyLearner(hcfg)
        learner.fit(obs(inp["fit"][0]), obs(inp["fit"][1]), obs(fit["X"]))
        reps[name] = {s: learner.transform(*inp[s]) for s in splits}
        info[name] = learner.describe()
        log(f"    head {name}: {learner.fit_seconds_:.0f}s")
    if w_mask is not None:            # missing W: zero the learned W~ and append the missing indicator
        for name, by_split in reps.items():
            if name == "_base":
                continue
            for s, (zt, wt) in by_split.items():
                miss = ~np.asarray(w_mask[s], bool)
                wt = np.array(wt, dtype=np.float32, copy=True)
                wt[miss] = 0.0
                by_split[s] = (zt, np.column_stack([wt, miss.astype(np.float32)]))
        info["w_missing"] = {s: float(1 - np.mean(w_mask[s])) for s in w_mask}
    return reps, info
