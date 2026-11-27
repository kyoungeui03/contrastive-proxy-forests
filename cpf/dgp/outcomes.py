"""Non-survival outcomes on the survival benchmark's datasets.

Every survival case is built on ONE linear predictor eta_a(X, U) (cpf.dgp.core.event_eta, kept in CoreSample as
eta_t0 / eta_t1): the case's confounding strength beta_u, its linear or nonlinear outcome surface and, in EMOD, effect
modification by U; treatment adds a constant tau_logHR on that scale.  The non-survival outcomes keep the predictor and
replace only the link, so no new effect parameter is invented:

  continuous  Y = -eta_A(X, U) + sigma_y eps,  eps ~ N(0, 1)          identity link
              tau(X, U) = -(eta_1 - eta_0) = -tau_logHR [- tau_u_mod U]     constant except EMOD
  binary      P(Y = 1 | A, X, U) = sigmoid(b_y - eta_A(X, U))         logit link; Y = 1 is the good outcome
              tau(X, U) = sigmoid(b_y - eta_1) - sigmoid(b_y - eta_0)     risk difference

tau > 0 = benefit, as for the survival targets.  b_y is a POPULATION quantity: calibrated once per dataset on a
20,000-row draw so that the untreated population averages P(Y(0) = 1) = 0.5.

Random streams: the calibration draw uses OUTCOME_PARAM_STREAM and the row noise [seed, split, OUTCOME_ROW_STREAM],
streams no other generator uses.  X, U, V, A and the modalities therefore stay bit-identical to the survival dataset
with the same seed, and Stage 1 (which never sees an outcome) is unchanged.  Both outcome types are drawn on every call
(the noise of the continuous outcome first, the uniforms of the binary one second), so the outcome of one kind does not
depend on which kinds a run requests.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import SPLIT_IDS, CoreConfig, CoreParams, CoreSample, calibrate_intercept, event_eta, sigmoid

OUTCOME_PARAM_STREAM = 9_001
OUTCOME_ROW_STREAM = 9_002
OUTCOME_KINDS = ("continuous", "binary")


@dataclass(frozen=True)
class OutcomeParams:
    b_y: float                 # binary intercept: mean_{X,U} sigmoid(b_y - eta_0) = binary_base_rate
    sigma_y: float = 1.0       # sd of the continuous outcome's noise
    binary_base_rate: float = 0.5


def draw_outcome_params(cfg: CoreConfig, pr: CoreParams, seed: int, *, sigma_y: float = 1.0,
                        binary_base_rate: float = 0.5) -> OutcomeParams:
    rng = np.random.default_rng([int(seed), OUTCOME_PARAM_STREAM])
    nc = int(cfg.n_calibration)
    Xc = rng.normal(size=(nc, cfg.p_x))
    Uc = rng.normal(size=nc)
    Rc, Qc = rng.normal(size=nc), rng.normal(size=nc)          # only read when the case uses them (ZY / ASYM)
    eta0, _ = event_eta(Xc, Uc, cfg, pr, Rc, Qc)
    b_y = float(calibrate_intercept(-eta0, float(binary_base_rate)))
    return OutcomeParams(b_y=b_y, sigma_y=float(sigma_y), binary_base_rate=float(binary_base_rate))


def _split_id(split) -> int:
    return SPLIT_IDS[split] if isinstance(split, str) else int(split)


def sample_outcomes(s: CoreSample, op: OutcomeParams, seed: int, split) -> dict:
    """{kind: observed outcome} for one split; both kinds are always drawn (fixed stream order)."""
    rng = np.random.default_rng([int(seed), _split_id(split), OUTCOME_ROW_STREAM])
    eps = rng.normal(size=s.n)
    u01 = rng.random(s.n)
    eta_a = np.where(np.asarray(s.A) == 1, s.eta_t1, s.eta_t0)
    return {"continuous": -eta_a + op.sigma_y * eps,
            "binary": (u01 < sigmoid(op.b_y - eta_a)).astype(float)}


def mean_potential_outcomes(kind: str, s: CoreSample, op: OutcomeParams):
    """(E[Y(0) | X, U], E[Y(1) | X, U]) row by row."""
    if kind == "continuous":
        return -np.asarray(s.eta_t0, float), -np.asarray(s.eta_t1, float)
    if kind == "binary":
        return sigmoid(op.b_y - np.asarray(s.eta_t0, float)), sigmoid(op.b_y - np.asarray(s.eta_t1, float))
    raise ValueError(f"unknown outcome kind {kind!r}; expected one of {OUTCOME_KINDS}")


def true_tau(kind: str, s: CoreSample, op: OutcomeParams) -> np.ndarray:
    """The individual effect tau(X, U) = E[Y(1) - Y(0) | X, U] (> 0 = benefit)."""
    m0, m1 = mean_potential_outcomes(kind, s, op)
    return m1 - m0
