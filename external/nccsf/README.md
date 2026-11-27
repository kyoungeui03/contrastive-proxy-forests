# Vendored NC-CSF engine

A snapshot of `censored/` and `non_censored/` from
[github.com/kyoungeui03/nccsf](https://github.com/kyoungeui03/nccsf), branch `feat/dual-estimand-survprob`,
commit `b9a8ee3`. Only the modules CPF imports are included: the final model and its conditional shim, the CSF
baseline, the R `grf` wrapper and the xgboost backends (`censored/`), and the non-censored model with its EconML
baseline (`non_censored/`). `censored/__init__.py` still lists lazy exports for modules that are not shipped here;
CPF never imports them.

`cpf.engine.verify_engine()` checks the load-bearing lines of the engine's corrections before every run and refuses
an engine that lacks them.

One change, marked `# CPF patch`: `FinalNoncensoredModel(n_jobs=...)` is forwarded to the final `CausalForestDML`
(upstream leaves EconML's default `n_jobs=-1`, which on a cluster node starts one worker per core of the node). The
default stays -1, so the upstream behaviour is unchanged unless a caller passes `n_jobs`. CPF checks the patch with
`cpf.general.verify_noncensored()`.
