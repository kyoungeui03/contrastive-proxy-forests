# Contrastive Proxy Forests (CPF)

Code and results for

> Kyoungeui Hong, Zijun Gao\*, Ruishan Liu\*. **Contrastive Proxy Forests: Completeness-Preserving Proxy
> Learning from Multimodal Records.** Manuscript in preparation. (\* co-corresponding authors)

Proximal causal inference removes unmeasured confounding with two proxies of the confounder, an
outcome-side proxy W and a treatment-side proxy Z. In practice the proxies are a few variables picked by
hand from a structured table, although clinical notes and physiological waveforms carry much more
information about the confounder. CPF learns both proxies from two such records. Under the proximal
conditions the confounder is the only link between a treatment-side and an outcome-side record beyond
the covariates X, so CPF keeps what the two records **share given X** and drops modality-specific
variation ("style"), which generic compression such as PCA tends to keep. The learning step has a
closed form, an X-conditional ridge canonical correlation analysis fitted on a separate unlabeled pool,
and its output goes to the negative-control causal survival forest
[NC-CSF](https://github.com/kyoungeui03/nccsf), which estimates conditional average treatment effects
on right-censored outcomes.

## Pipeline

```mermaid
flowchart LR
    subgraph S1["Stage 1: unlabeled pool, no treatment or outcome"]
        MZ["treatment-side record M_z<br/>(clinical notes)"] --> DZ["raw-input dictionary<br/>embedding + TF-IDF / token features"]
        MW["outcome-side record M_w<br/>(ECG waveform)"] --> DW["raw-input dictionary<br/>embedding + spectrum up to bandwidth B"]
        DZ --> CCA["X-conditional ridge CCA<br/>B and ridge chosen without labels"]
        DW --> CCA
        X1["covariates X"] --> CCA
    end
    subgraph S2["Stage 2: analysis sample"]
        CCA -->|"fixed maps a, b"| P["Z~ = a(M_z), W~ = b(M_w)"]
        P --> NC["NC-CSF on (X, A, T, Delta, Z~, W~)"]
        NC --> TAU["CATE on RMST or<br/>survival probability"]
    end
```

The arm `cpf_cca` is CPF. The other arms of the paper replace one part of it: PCA instead of CCA
(`nccsf`, the common practice), no X-conditioning (`cpf_cca_nox`), the proxies used as covariates
without the bridge functions (`csf_cca`), an InfoNCE head instead of the closed form (`cpf_infonce`),
other representation learners (`nccsf_pls`, `nccsf_dcca`, `nccsf_embed`, `nccsf_dict`), the true
confounder (`nccsf_oracle`), and external baselines (`grf_cov`, `grf_x`, `grf_full`, `rsf_t_cov`,
`rsf_s_cov`, `csf_x`). `cpf/arms.py` lists them.

## Repository layout

| Path | Contents |
|---|---|
| `cpf/representations.py` | every proxy representation of one dataset, fitted on the pool only |
| `cpf/encoders/` | base encoders, the raw-input dictionary, the CCA / PCA / PLS projectors, Deep CCA, the InfoNCE head |
| `cpf/engine.py`, `cpf/serving.py` | the NC-CSF engine wrapper: engine verification, clipping, out-of-fold serving, Dirichlet weights |
| `cpf/dgp/` | the synthetic data-generating model: 12 cases, the settings, token and waveform modalities, outcomes |
| `cpf/bench.py`, `cpf/arms.py`, `cpf/baselines.py` | one synthetic dataset end to end, the arm registry, the random survival forest baselines |
| `cpf/general.py` | continuous and binary outcomes (non-censored NC-CSF and a causal forest) |
| `cpf/stats.py`, `cpf/metrics.py` | censoring weights, horizon guard, bootstrap intervals and p values, E-values; CATE metrics |
| `cpf/realdata/` | the NHANES and MIMIC-IV bundles, and the point-fit and bootstrap core of the real-data runner |
| `cpf/mimic/` | MIMIC-IV derived tables, the atrial-fibrillation cohort, clinical notes, ECGs |
| `external/nccsf/` | the NC-CSF engine, vendored at commit `b9a8ee3` of [kyoungeui03/nccsf](https://github.com/kyoungeui03/nccsf) |
| `scripts/` | runners, report and figure scripts, numerical checks of the theory |
| `paper/` | every table body and figure of the paper, the per-dataset results they come from, and the real-data aggregates |

## Where each result in the paper comes from

Every script below reads either the raw run outputs in `results/` or the published files in `paper/`.

| Paper item | Script (`scripts/`) | Published input (`paper/`) |
|---|---|---|
| Figure 1(b), the pipeline | `make_pipeline_figure.py` | |
| Style sweep (the predicted transition) and its appendix table | `report_synthetic.py` (`fig_phase`, `tab_phase_body`) | `runs/bench_style_sweep_raw` |
| Proxies from other representation learners (main and appendix) | `report_synthetic.py` (`tab_reps_body`, `tab_reps_sp_body`); oracle and X-only rows from `report_ablation.py` | `runs/bench_baselines_raw`, `runs/bench_paper_raw` |
| How much to compress, and how much unlabeled data | `fig_tradeoff.py` | `runs/bench_dsweep_d*_raw`, `runs/bench_rawproxy*_raw`, `runs/bench_pool_sweep_raw` |
| Raw records versus learned proxies (main and appendix) | `report_raw_proxies.py` | `runs/bench_rawproxy*_raw`, `runs/general_rawproxy*` |
| Ablation, group means with the oracle gap, external baselines, change by setting | `report_ablation.py` | `runs/bench_paper_raw`, `runs/bench_paper` |
| One set of proxies for survival, continuous and binary outcomes | `report_outcomes.py` (`tab_general_body`); survival rows from `report_ablation.py` | `runs/general_main` |
| Real data with answers known from trials | `report_real.py` (`tab_real_body`) | `realdata/` |
| Style in the MIMIC-IV records | `realdata/mimic_style_check.py` | `realdata/mimic_style_check.json` |
| Pool size and proxy dimension (appendix) | `report_synthetic.py` (`tab_pool_body`, `tab_dsweep_body`, `fig_pool`, `fig_dsweep`) | `runs/bench_pool_sweep_raw`, `runs/bench_dsweep_d*_raw` |
| Box plots by setting and the scale sweeps over n and p_x | `make_appendix_figures.py` | `data/synthetic_rows.csv` |
| Data-generating model and full per-setting tables | (static tables) | `tables/dgp_table.tex`, `tables/full_tables.tex` |
| Proofs: numerical checks of the lemmas and theorems | `verify_theory.py`, `verify_completeness.py` | |

`paper/runs/<run>.csv.gz` holds one row per dataset, target and arm with the CATE metrics on the
20,000 held-out rows of the dataset. The rows of the embedding run `bench_paper` give the ablation rows
without the dictionary. They also supply the X-only and true-U rows of the main run, which do not
depend on the Stage-1 inputs and were therefore not refitted with raw inputs.

## Installation

Python 3.10 or later. Install [PyTorch](https://pytorch.org) for your platform first (CPU is enough),
then

```bash
pip install -r requirements.txt
```

The GRF baselines (`grf_cov`, `grf_x`, `grf_full`) call R's `grf::causal_survival_forest`, so they need R
with `install.packages("grf")`. The NC-CSF engine is vendored in `external/nccsf`, and
`cpf.engine.verify_engine()` refuses an engine that lacks its corrections.

## Rebuilding the paper's tables and figures from the published results

No data are needed. Each command rewrites the matching files in `paper/`, and the table bodies come out
byte for byte the same.

```bash
python scripts/report_synthetic.py --root paper
python scripts/report_raw_proxies.py --root paper
python scripts/report_outcomes.py --root paper/runs/general_main.csv.gz
python scripts/report_ablation.py --root paper/runs/bench_paper_raw.csv.gz --input-free-from paper/runs/bench_paper.csv.gz
python scripts/report_real.py --nhanes paper --mimic paper
python scripts/fig_tradeoff.py --root paper
python scripts/make_appendix_figures.py
python scripts/make_pipeline_figure.py
```

## Re-running the synthetic benchmark

Each run is a list of datasets (`--plan`) split into shards. Shard `i` of `N` takes every dataset whose
index is `i` modulo `N`, writes `rows.jsonl` and resumes where it stopped. The loop below runs the 15
shards one after another. On a cluster they run as an array job (`--shard-index $SLURM_ARRAY_TASK_ID`).

```bash
run() {   # run <runner> <name> <arguments>
  runner=$1; name=$2; shift 2
  for i in $(seq 0 14); do
    python scripts/$runner "$@" --shard-index $i --n-shards 15 --out results/$name/shard_$(printf %03d $i)
  done
}
B="--stage1-fit pretrain --horizon 0.75"
run run_bench_shard.py bench_paper           --plan paper11 --arms paper --inputs embed $B
run run_bench_shard.py bench_paper_raw       --plan paper11 --arms paper --inputs raw $B --reuse-from results/bench_paper
run run_bench_shard.py bench_scale_n_raw     --plan scale_n --arms paper --inputs raw $B
run run_bench_shard.py bench_scale_x_raw     --plan scale_x --arms paper --inputs raw $B
run run_bench_shard.py bench_style_sweep_raw --plan style_sweep --arms style_sweep --inputs raw $B
run run_bench_shard.py bench_pool_sweep_raw  --plan pool_sweep --arms pool_sweep --inputs raw $B
for d in 2 4 8 16 32; do
  run run_bench_shard.py bench_dsweep_d${d}_raw --plan dsweep --arms dsweep --d $d --inputs raw $B
done
run run_bench_shard.py bench_baselines_raw   --plan paper11 --arms baselines --inputs raw $B
run run_bench_shard.py bench_rawproxy_raw    --plan dsweep --arms rawproxy --inputs raw $B
run run_bench_shard.py bench_rawproxy_dict_raw --plan dsweep --arms rawproxy_dict --inputs raw $B
run run_general_shard.py general_main          --plan general --arms general
run run_general_shard.py general_rawproxy      --plan dsweep --arms rawproxy
run run_general_shard.py general_rawproxy_dict --plan dsweep --arms rawproxy_dict
```

Then the report scripts read `results/` by default, and `scripts/export_runs.py` writes the compact
per-dataset files of `paper/runs`. Every dataset draws its own seed from its case, setting and
repetition, so the results do not depend on the number of shards. The raw dictionary handed to NC-CSF
uncompressed (`rawproxy_dict`) is slow: a single fit takes hours.

The paper's main runs used plan `main`, which skips ZY, AW and HNIS (settings that violate a proximal
assumption or lose the sign of U) and also contains ASYM, NONPH and SWAP, which the paper does not
report. Plan `paper11` holds exactly the 700 datasets of the reported settings, with the same seeds.

## Real data

**NHANES 2003–2006** (public, with the 2019 linked mortality files): supplements and statins against
all-cause death. The treatment-side record is the 24-hour dietary recall and the outcome-side record is
7-day accelerometry.

```bash
bash scripts/realdata/fetch_nhanes.sh
python scripts/realdata/prepare.py nhanes_supp nhanes_statin nhanes_supp_tab nhanes_statin_tab
for b in nhanes_supp nhanes_statin; do
  python scripts/realdata/run_real.py benchmark --bundle $b --arms real --inputs raw --n-boot 250
  for v in t1 t2 t3 t4; do
    python scripts/realdata/run_real.py benchmark --bundle ${b}_tab --tab-version $v --n-boot 250
  done
done
```

**MIMIC-IV** (PhysioNet; MIMIC-IV 3.1 and MIMIC-IV-Note 2.2 need credentialed access and a data use
agreement, while MIMIC-IV-ECG 1.0 is open): warfarin at discharge against no anticoagulation after a
first admission with atrial fibrillation, with death within 360 days and ischemic stroke within 243 days.
The treatment-side record is the clinical notes before the treatment decision and the outcome-side
record is the latest 12-lead ECG. The inputs are read from `data/` (or from `CPF_MIMIC_RAW`,
`CPF_MIMIC_NOTE` and `CPF_MIMIC_ECG`).

```bash
python -m cpf.mimic.derived --raw data/mimiciv/3.1 --out data/mimiciv/derived
python cpf/mimic/cohort_af_warfarin.py --track af_death
python cpf/mimic/cohort_af_warfarin.py --track af_death --population pool
python scripts/data/fetch_physionet.py index
python scripts/data/prepare_mimic_ecg.py select --cohort results/mimic/cohorts/mimic_af_warfarin_death.csv
python scripts/data/prepare_mimic_ecg.py select-pool --cohort results/mimic/cohorts/mimic_af_warfarin_death_pool.csv
python scripts/data/fetch_physionet.py records --paths results/mimic/ecg/cohort_ecg_records.csv
python scripts/data/fetch_physionet.py records --paths results/mimic/ecg/pool_ecg_records.csv
python scripts/realdata/prepare.py mimic_af
python scripts/realdata/run_real.py benchmark --bundle mimic_af --arms real --inputs raw --n-boot 250
python scripts/realdata/run_real.py benchmark --bundle mimic_af --arms real --inputs raw --n-boot 250 --endpoint stroke
for v in t1 t2 t3 t4 t5; do
  python scripts/realdata/run_real.py benchmark --bundle mimic_af --tab-version $v --n-boot 250
  python scripts/realdata/run_real.py benchmark --bundle mimic_af --tab-version $v --n-boot 250 --endpoint stroke
done
python scripts/realdata/mimic_style_check.py
python scripts/report_real.py
```

## Data and privacy

This repository holds no patient data. `paper/realdata/` holds only aggregate results: the average
effects with their bootstrap intervals for the arms in the paper's table, the run settings, the
label-free Stage-1 choices, the unadjusted Kaplan–Meier RMST differences, and the R² values of the
style check. The real-data runner
writes per-patient fits and bootstrap replicates next to its headline files in `results/`, and the
bundle builders write derived per-patient features to `data/`. Both folders are ignored by git, and their
MIMIC-derived contents fall under the PhysioNet data use agreement.

## Notes

- This is a minimized extract of the authors' analysis repository. Arms, settings, data sources and
  helpers that the paper does not use were removed, the report scripts were renamed, and every output
  now goes to `paper/`. The code that remains is otherwise unchanged apart from comments. The dataset
  grid, the seeds and every run setting are identical to those of the paper's runs.
- The base autoencoders are trained with PyTorch, so the last digits can differ between machines. A
  dataset's Stage-1 fit is cached (`reps_cache/`), so a resumed shard scores its remaining arms on the
  same proxies.

## Citation

This work:

```bibtex
@misc{hong2026cpf,
  title     = {Contrastive Proxy Forests: Completeness-Preserving Proxy Learning from Multimodal Records},
  author    = {Hong, K. and Gao, Z. and Liu, R.},
  year      = {2026},
  note      = {arXiv:2611.32708}
}
```

The NC-CSF engine:

```bibtex
@inproceedings{gao2026nccsf,
  title     = {Causal Survival Forests with Negative Controls},
  author    = {Gao, Z. and Hong, K. and Ma, L. and Wu, Q. and Izzo, Z. and Liu, R.},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  note      = {arXiv:2608.19749}
}
```

## License

MIT. See [LICENSE](LICENSE).
