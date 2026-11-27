"""MIMIC-IV inputs of the real-data experiment (AF, warfarin at discharge -> death / ischemic stroke).

  derived             : the four derived tables the cohort builder reads, built from the MIMIC-IV hosp module
  cohort_af_warfarin  : the cohort (duckdb over the derived tables and the raw diagnoses / admissions)
  notes               : clinical notes in the window before the treatment decision (MIMIC-IV-Note), with the
                        ECG-transcription and treatment sentences removed
  ecg                 : the 12-lead ECG of the same window (MIMIC-IV-ECG)

cpf.realdata.mimic assembles them into the analysis bundle.
"""
