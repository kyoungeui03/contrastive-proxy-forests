"""Real-data experiments.

  common     : data root, bundle format, label-free base embeddings, TF-IDF features
  nhanes     : NHANES 2003-2006 -> healthy-user benchmark bundles (real supplement / statin use and mortality;
               Z = 24-h diet recall food tokens, W = 7-day minute-level accelerometry)
  mimic      : MIMIC-IV -> atrial fibrillation bundle (warfarin at discharge; death and ischemic stroke;
               Z = clinical notes, W = 12-lead ECG)
  inference  : point fit + Dirichlet bootstrap of one arm on a bundle, and the summaries the paper reports

A bundle keeps the Stage-1 POOL (patients never analysed: Stage 1 is fitted there only, so the exclusion restrictions
are inherited exactly) apart from the ANALYSIS rows.  Raw data never enter the repository.
"""
