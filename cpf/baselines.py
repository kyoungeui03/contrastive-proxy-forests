"""Hidden-confounding-blind survival learners with a TARGET-AGNOSTIC contract:

    fit(F, A, time, event)            F = covariate matrix the arm is allowed to see
    tau(F, target, horizon) -> tau    survprob: S1(h|F) - S0(h|F);  RMST: RMST1(h|F) - RMST0(h|F)

They estimate survival curves, so one fit serves both scales (the bench calls tau twice).

  RSFTLearner  two random survival forests (sksurv), one per arm
  RSFSLearner  one random survival forest with A as a feature

R grf::causal_survival_forest and the NC-CSF engines are target-SPECIFIC and live in cpf.engine.
"""
from __future__ import annotations


import numpy as np

from .engine import clip_bound
from .stats import rmst_from_step_survival, survprob_from_step_survival

def _clip(tau, target, horizon):
    b = clip_bound(target, horizon)
    tau = np.asarray(tau, float).ravel()
    return np.clip(tau, -b, b) if np.isfinite(b) else tau


def _surv_y(time, event):
    from sksurv.util import Surv
    return Surv.from_arrays(event=np.asarray(event, bool), time=np.asarray(time, float))


def _summarize(times, S, target, horizon):
    if target == "survival.probability":
        return survprob_from_step_survival(times, S, horizon)
    if target == "RMST":
        return rmst_from_step_survival(times, S, horizon)
    raise ValueError(target)


class _RSFBase:
    target_agnostic = True

    def __init__(self, *, n_estimators=300, min_samples_leaf=20, random_state=42, n_jobs=1, **_):
        self.kw = dict(n_estimators=int(n_estimators), min_samples_leaf=int(min_samples_leaf),
                       random_state=int(random_state), n_jobs=int(n_jobs), low_memory=False)

    @staticmethod
    def _curves(model, F):
        S = model.predict_survival_function(np.asarray(F, float), return_array=True)
        return np.asarray(model.unique_times_, float), np.asarray(S, float)


class RSFTLearner(_RSFBase):
    def fit(self, F, A, time, event):
        from sksurv.ensemble import RandomSurvivalForest
        F, A = np.asarray(F, float), np.asarray(A, int)
        t, e = np.asarray(time, float), np.asarray(event, int)
        self.m1 = RandomSurvivalForest(**self.kw).fit(F[A == 1], _surv_y(t[A == 1], e[A == 1]))
        self.m0 = RandomSurvivalForest(**self.kw).fit(F[A == 0], _surv_y(t[A == 0], e[A == 0]))
        return self

    def tau(self, F, *, target, horizon):
        t1, S1 = self._curves(self.m1, F)
        t0, S0 = self._curves(self.m0, F)
        return _clip(_summarize(t1, S1, target, horizon) - _summarize(t0, S0, target, horizon), target, horizon)


class RSFSLearner(_RSFBase):
    def fit(self, F, A, time, event):
        from sksurv.ensemble import RandomSurvivalForest
        F = np.column_stack([np.asarray(F, float), np.asarray(A, float)])
        self.m = RandomSurvivalForest(**self.kw).fit(F, _surv_y(time, event))
        return self

    def tau(self, F, *, target, horizon):
        F = np.asarray(F, float)
        t1, S1 = self._curves(self.m, np.column_stack([F, np.ones(len(F))]))
        t0, S0 = self._curves(self.m, np.column_stack([F, np.zeros(len(F))]))
        return _clip(_summarize(t1, S1, target, horizon) - _summarize(t0, S0, target, horizon), target, horizon)


