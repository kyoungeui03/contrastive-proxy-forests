#!/usr/bin/env python3
"""Select the AF cohort's ECGs from record_list.csv, report coverage per window, write the
fetch list; after fetching, build the cached (n, 12, 5000) tensor.

  python scripts/data/prepare_mimic_ecg.py select     # -> results/mimic/ecg/cohort_ecg_records.csv + coverage.json
  python scripts/data/prepare_mimic_ecg.py tensor     # -> results/mimic/modality_cache/ecg_<md5>_<window>.npz
  python scripts/data/prepare_mimic_ecg.py select-pool --cohort results/mimic/cohorts/mimic_af_warfarin_death_pool.csv
      # the Stage-1 pool: ONE primary-window ECG per pool subject -> results/mimic/ecg/pool_ecg_records.csv
      # then: python scripts/data/fetch_physionet.py records --paths results/mimic/ecg/pool_ecg_records.csv --conns 6
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cpf.mimic.ecg import WINDOWS, build_ecg_tensor, choose_one, load_record_list, match_records   # noqa: E402
from cpf.paths import results_root                                                                   # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["select", "select-pool", "tensor"])
    ap.add_argument("--cohort", default=str(results_root() / "mimic/cohorts/mimic_af_warfarin_death.csv"))
    ap.add_argument("--ecg-root", default=os.environ.get("CPF_MIMIC_ECG", str(Path(__file__).resolve().parents[2] / "data/mimic-iv-ecg/1.0")))
    ap.add_argument("--window", default="primary")
    args = ap.parse_args()
    coh = pd.read_csv(args.cohort)
    root = Path(args.ecg_root).expanduser()
    out = results_root() / "mimic" / "ecg"
    out.mkdir(parents=True, exist_ok=True)
    if args.step == "select-pool":
        rl = load_record_list(root)
        one = choose_one(match_records(coh, rl, WINDOWS["primary"]))
        one[["person_id", "study_id", "ecg_time", "path"]].to_csv(out / "pool_ecg_records.csv", index=False)
        cov = {"pool_n": int(len(coh)), "pool_with_primary_ecg": int(len(one)),
               "coverage": float(coh["person_id"].isin(one["person_id"]).mean()),
               "download_est_GB": round(len(one) * 121_000 / 1e9, 2)}
        (out / "pool_coverage.json").write_text(json.dumps(cov, indent=2))
        print(json.dumps(cov, indent=2))
        return 0
    if args.step == "select":
        rl = load_record_list(root)
        cov = {"cohort_n": int(len(coh)), "record_list_rows": int(len(rl)),
               "cohort_subjects_with_any_ecg": int(coh["person_id"].isin(rl["subject_id"]).sum())}
        for name, w in WINDOWS.items():
            m = match_records(coh, rl, w)
            one = choose_one(m)
            av = coh["person_id"].isin(one["person_id"])
            cov[name] = {"records": int(len(m)), "patients": int(one["person_id"].nunique()),
                         "coverage": float(av.mean()), "coverage_treated": float(av[coh["A"] == 1].mean()),
                         "coverage_control": float(av[coh["A"] == 0].mean()),
                         "median_hours_from_admission_of_chosen": float(one["hours_from_admission"].median()) if len(one) else None}
            if name == "download":
                # fetch order: each patient's primary-window ECG first, then the sensitivity-window
                # choices, then the rest -- so the primary analysis is ready long before the tail
                prio = []
                for w2 in ("primary", "pre_adm", "adm24"):
                    prio += choose_one(match_records(coh, rl, WINDOWS[w2]))["path"].tolist()
                order = list(dict.fromkeys(prio + m["path"].tolist()))
                m = m.set_index("path").loc[order].reset_index()
                m[["person_id", "study_id", "ecg_time", "path"]].to_csv(out / "cohort_ecg_records.csv", index=False)
                cov["download_est_GB"] = round(len(m) * 121_000 / 1e9, 2)
        (out / "coverage.json").write_text(json.dumps(cov, indent=2))
        print(json.dumps(cov, indent=2))
        return 0
    md5 = hashlib.md5(Path(args.cohort).read_bytes()).hexdigest()[:10]
    cache = results_root() / "mimic" / "modality_cache" / f"ecg_{md5}_{args.window}.npz"
    ecg, av, chosen = build_ecg_tensor(coh, root, args.window, cache=cache)
    print(json.dumps({"cache": str(cache), "shape": list(ecg.shape), "coverage": float(av.mean()),
                      "chosen_records": int(len(chosen)), "unreadable": int(len(chosen) - av.sum())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
