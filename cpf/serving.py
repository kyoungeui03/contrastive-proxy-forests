"""Prediction modes for a fitted FinalCensoredModel.

The engine is read, never patched.

  production  K refit nuisances averaged, all trees.  CORRECT for genuinely NEW rows
              (train -> held-out test); the engine's documented train/test path.
  oof         stage-1 strict out-of-fold bridge (`_train_x_final`), all trees.  The honest
              in-sample serving for rows that ARE the training rows (cohort members).
  oof_oob     as oof, but only trees that did not draw the row (diagnostic).

Both oof modes require the predicted rows to BE the training rows, in order; a bootstrap
replicate satisfies that only under the Dirichlet scheme (resample index = arange(n)).
The caller must declare `training_rows=True`; the row count is verified too.
"""
from __future__ import annotations

import numpy as np

PREDICTION_MODES = {
    "production": {"bridge": "k_refit_average", "forest": "all_trees", "requires_training_rows": False},
    "oof":        {"bridge": "stage1_oof",      "forest": "all_trees", "requires_training_rows": True},
    "oof_oob":    {"bridge": "stage1_oof",      "forest": "oob_trees", "requires_training_rows": True},
}
DEFAULT_PREDICTION_MODE = "production"
PREDICTION_RULE_VERSION = "v1-stage1-oof-serving"


class PredictionModeUnavailable(RuntimeError):
    """The engine build does not expose what this mode needs."""


def _final_wrapper(model):
    dml = getattr(model, "_dml_model", None)
    fm = getattr(dml, "_ortho_learner_model_final", None)
    if fm is None or not hasattr(fm, "predict"):
        raise PredictionModeUnavailable("engine does not expose _dml_model._ortho_learner_model_final.predict")
    return fm


def _grf(model):
    fm = _final_wrapper(model)
    wrap = getattr(getattr(fm, "_base_model_final", None), "_model_final", None)
    grf = getattr(wrap, "_model", None)
    if wrap is None or grf is None or not hasattr(grf, "oob_predict"):
        raise PredictionModeUnavailable("engine does not expose the GRF with oob_predict()")
    return wrap, grf


def _training_x_final(model, n_expected: int) -> np.ndarray:
    xf = getattr(model, "_train_x_final", None)
    if xf is None:
        raise PredictionModeUnavailable("fitted model carries no _train_x_final")
    xf = np.asarray(xf, dtype=float)
    if xf.ndim != 2 or xf.shape[0] != int(n_expected):
        raise ValueError(
            f"out-of-fold serving needs the prediction rows to BE the training rows, in order, "
            f"but _train_x_final has {xf.shape[0]} rows against {n_expected} rows to predict. "
            f"An i.i.d. bootstrap replicate (resample != arange(n)) cannot be served out-of-fold; "
            f"use the Dirichlet scheme.")
    return xf


def predict_tau(model, *, X, W, Z, mode: str | None, training_rows: bool = False) -> np.ndarray:
    key = mode or DEFAULT_PREDICTION_MODE
    if key not in PREDICTION_MODES:
        raise ValueError(f"unknown prediction mode {key!r}; choose from {sorted(PREDICTION_MODES)}")
    spec = PREDICTION_MODES[key]
    n = int(len(np.asarray(X)))
    if spec["requires_training_rows"]:
        if not training_rows:
            raise ValueError(f"prediction mode {key!r} serves the stage-1 out-of-fold bridge, indexed by "
                             "training row; the caller must declare training_rows=True.")
        xf = _training_x_final(model, n)
        if spec["forest"] == "oob_trees":
            wrap, grf = _grf(model)
            raw = np.asarray(grf.oob_predict(wrap._combine(xf)), dtype=float)
            tau = raw.reshape(xf.shape[0], -1)[:, 0]
        else:
            tau = np.asarray(_final_wrapper(model).predict(xf), dtype=float).ravel()
    else:
        tau = np.asarray(model.effect_from_components(np.asarray(X, float), np.asarray(W, float),
                                                      np.asarray(Z, float)), dtype=float).ravel()
    if len(tau) != n:
        raise RuntimeError(f"prediction mode {key!r} returned {len(tau)} tau for {n} rows")
    return tau
