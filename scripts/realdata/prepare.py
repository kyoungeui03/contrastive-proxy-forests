#!/usr/bin/env python3
"""Build the real-data bundles from the raw downloads under $CPF_REALDATA (default data/realdata).

  python scripts/realdata/prepare.py nhanes_supp nhanes_statin           # NHANES 2003-2006: supplements, statins
  python scripts/realdata/prepare.py nhanes_supp_tab nhanes_statin_tab   # + the hand-picked tabular proxies t1..t4
  python scripts/realdata/prepare.py mimic_af                            # MIMIC-IV AF: warfarin -> death / stroke

NHANES files: scripts/realdata/fetch_nhanes.sh (public).  MIMIC-IV, MIMIC-IV-Note and MIMIC-IV-ECG: PhysioNet
(credentialed for the first two); see the README.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cpf.realdata import mimic, nhanes  # noqa: E402

BUILDERS = {
    "nhanes_supp": lambda: nhanes.build("supp"),
    "nhanes_statin": lambda: nhanes.build("statin"),
    "nhanes_supp_tab": lambda: nhanes.build_tab("nhanes_supp"),
    "nhanes_statin_tab": lambda: nhanes.build_tab("nhanes_statin"),
    "mimic_af": lambda: mimic.build("mimic_af"),
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(BUILDERS)
    bad = [n for n in names if n not in BUILDERS]
    if bad:
        raise SystemExit(f"unknown bundles {bad}; known {list(BUILDERS)}")
    for n in names:
        print(f"=== {n}", flush=True)
        BUILDERS[n]()
