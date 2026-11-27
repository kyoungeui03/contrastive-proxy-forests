"""CPF: Contrastive Proxy Forests.

Stage 1 learns the two negative-control proxies (Z~, W~) from a treatment-side and an outcome-side record by an
X-conditional ridge CCA of their raw-input dictionaries, fitted on an unlabeled pool.  Stage 2 hands them to the
NC-CSF engine (the snapshot vendored in external/nccsf), which estimates the conditional average treatment effect
tau(x) on a right-censored outcome.

The engine is not modified.  cpf.engine locates it, checks it for the corrections listed in
cpf.engine.REQUIRED_FIXES and wraps it.
"""
__version__ = "0.1.0"
