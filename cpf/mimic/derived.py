"""The four derived MIMIC-IV tables that the AF cohort builder reads, materialised as parquet with DuckDB.

    python -m cpf.mimic.derived --raw data/mimiciv/3.1 --out data/mimiciv/derived

  core_admissions.parquet   admissions joined with patients and the first service (dates, age, insurance, language, dod)
  target_meds.parquet       prescriptions of the listed drug classes, with routes and coverage windows
  diagnosis_flags.parquet   per-admission diagnosis flags (ICD-9 / ICD-10 groups)
  target_labs.parquet       selected laboratory values (LAB_ITEMIDS)

This is the builder that produced the tables of the paper's runs.  It is shared with other studies, so its drug,
diagnosis and laboratory lists cover more than the AF cohort needs.  The lists matter: the cohort's covariate
prior_med_count_log counts the distinct drugs in target_meds.
"""
from __future__ import annotations

import logging
import os
from dataclasses import replace
from pathlib import Path
from typing import Any



logger = logging.getLogger(__name__)


LAB_ITEMIDS: dict[str, tuple[int, ...]] = {
    "hemoglobin": (50811, 51222, 51640),
    "platelet": (51265, 53189),
    "inr": (51237, 51675),
    "creatinine": (50912, 52024, 52546),
    "albumin": (50862, 52022, 53085, 53138),
    "ck": (50910,),
    "alt": (50861, 53084),
    "ast": (50878, 53088),
    "ldh": (50954,),
    "ldl": (50905, 50906),
    "hdl": (50904,),
    "triglycerides": (51000,),
    "hba1c": (50852, 51631),
    # Round-2 endpoints. Each of these is drawn in essentially every inpatient stay, which
    # is the whole point: the statin/CK tracks failed Phase-1 QC because CK was measured in
    # only 16.4% of admissions, so a "no event" was indistinguishable from "never looked".
    # Potassium, glucose and WBC do not have that ascertainment problem.
    "potassium": (50971, 50822, 52610),
    "glucose": (50931, 50809, 52569),
    "wbc": (51301, 51300, 51755),
    # Null/discovery-track endpoints. Sodium, lactate, magnesium and bilirubin are
    # routine chemistries; the *_level entries are THERAPEUTIC DRUG MONITORING assays.
    #
    # A TDM level is the most mechanism-proximal endpoint a PK interaction can have:
    # the interaction's claim IS that co-exposure raises the victim's concentration,
    # so measuring the concentration tests the mechanism directly instead of the
    # downstream clinical event. It buys that at the cost of an ascertainment
    # asymmetry -- a level is drawn more often when toxicity is suspected, so adding
    # a perpetrator that prompts monitoring inflates apparent events. Any track built
    # on one of these must report the per-arm "level ever drawn" fraction alongside
    # the effect; see nulldisc/tdm_ascertainment.py.
    "sodium": (50983, 52623, 50824, 52455),
    "lactate": (50813, 52442, 53154),
    "magnesium": (50960,),
    "bilirubin": (50885, 53089),
    "digoxin_level": (50917,),
    "phenytoin_level": (50967,),
    "cyclosporine_level": (50914,),
    "lithium_level": (50957,),
    "vancomycin_level": (51009,),
}


def _import_duckdb():
    try:
        import duckdb  # type: ignore
    except ImportError as exc:  # pragma: no cover - exercised only in bare envs.
        raise ImportError(
            "building the MIMIC-IV tables requires duckdb (pip install duckdb)."
        ) from exc
    return duckdb


def _sql_path(path: Path) -> str:
    return str(path).replace("'", "''")


def _csv(raw_dir: Path, section: str, stem: str) -> Path:
    base = raw_dir / section
    gz = base / f"{stem}.csv.gz"
    if gz.exists():
        return gz
    plain = base / f"{stem}.csv"
    if plain.exists():
        return plain
    raise FileNotFoundError(f"Cannot find {stem}.csv[.gz] under {base}")


def _copy_query(con: Any, query: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con.execute(f"COPY ({query}) TO '{_sql_path(path)}' (FORMAT PARQUET)")


def _cache_paths(cache_dir: Path) -> dict[str, Path]:
    return {
        "core": cache_dir / "core_admissions.parquet",
        "meds": cache_dir / "target_meds.parquet",
        "dx": cache_dir / "diagnosis_flags.parquet",
        "labs": cache_dir / "target_labs.parquet",
    }


def _ensure_cache(raw_dir: Path, cache_dir: Path, *, threads: int, rebuild: bool) -> dict[str, Path]:
    duckdb = _import_duckdb()
    paths = _cache_paths(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if rebuild:
        for path in paths.values():
            if path.exists():
                path.unlink()

    con = duckdb.connect()
    con.execute(f"PRAGMA threads={int(threads)}")

    if not paths["core"].exists():
        logger.info("MIMIC cache: materializing core admissions -> %s", paths["core"])
        _copy_query(con, _core_query(raw_dir), paths["core"])

    if not paths["meds"].exists():
        logger.info("MIMIC cache: materializing target meds -> %s", paths["meds"])
        _copy_query(con, _meds_query(raw_dir), paths["meds"])

    if not paths["dx"].exists():
        logger.info("MIMIC cache: materializing diagnosis flags -> %s", paths["dx"])
        _copy_query(con, _diagnosis_query(raw_dir), paths["dx"])

    if not paths["labs"].exists():
        logger.info("MIMIC cache: materializing target labs -> %s", paths["labs"])
        _copy_query(con, _labs_query(raw_dir), paths["labs"])

    con.close()
    return paths


def _core_query(raw_dir: Path) -> str:
    admissions = _sql_path(_csv(raw_dir, "hosp", "admissions"))
    patients = _sql_path(_csv(raw_dir, "hosp", "patients"))
    services = _sql_path(_csv(raw_dir, "hosp", "services"))
    return f"""
        WITH svc AS (
            SELECT
                hadm_id,
                arg_min(curr_service, try_cast(transfertime AS TIMESTAMP)) AS curr_service
            FROM read_csv_auto('{services}', header=true)
            GROUP BY hadm_id
        )
        SELECT
            a.subject_id::BIGINT AS subject_id,
            a.hadm_id::BIGINT AS hadm_id,
            try_cast(a.admittime AS TIMESTAMP) AS admittime,
            try_cast(a.dischtime AS TIMESTAMP) AS dischtime,
            try_cast(a.deathtime AS TIMESTAMP) AS deathtime,
            a.admission_type,
            a.admission_location,
            a.insurance,
            a.language,
            a.race,
            a.hospital_expire_flag::INTEGER AS hospital_expire_flag,
            p.gender,
            p.anchor_age::DOUBLE AS anchor_age,
            p.anchor_year::INTEGER AS anchor_year,
            try_cast(p.dod AS DATE) AS dod,
            coalesce(svc.curr_service, 'UNK') AS curr_service,
            greatest(
                18.0,
                least(
                    91.0,
                    p.anchor_age::DOUBLE
                    + extract(year FROM try_cast(a.admittime AS TIMESTAMP))::DOUBLE
                    - p.anchor_year::DOUBLE
                )
            ) AS age
        FROM read_csv_auto('{admissions}', header=true) a
        JOIN read_csv_auto('{patients}', header=true) p
          ON a.subject_id = p.subject_id
        LEFT JOIN svc
          ON a.hadm_id = svc.hadm_id
        WHERE try_cast(a.admittime AS TIMESTAMP) IS NOT NULL
          AND try_cast(a.dischtime AS TIMESTAMP) IS NOT NULL
    """


# Routes with a LOCAL effect only. An administration by one of these is not a systemic exposure,
# so counting it as one puts patients into the treated arm who cannot possibly experience the
# systemic toxicity the track is about.
#
# Inhaled tobramycin and gentamicin eye drops, for example, are prescribed precisely BECAUSE they avoid systemic
# exposure.
#
# Deliberately a DENY list of unambiguously local routes rather than an allow list of systemic
# ones: an allow list would silently drop any systemic route not anticipated here, and silently
# shrinking a cohort is a worse failure than leaving one odd route in. Transdermal ('td'),
# sublingual ('sl'), rectal ('pr'), intraperitoneal ('ip') and intra-arterial ('ia') are all kept
# because they DO give systemic exposure.
NON_SYSTEMIC_ROUTES: tuple[str, ...] = (
    # ophthalmic
    "both eyes", "right eye", "left eye", "ou", "od", "os", "ivt",
    # otic
    "both ears", "right ear", "left ear", "ad", "as", "au",
    # topical / inhaled / nasal / vaginal
    "tp", "ih", "neb", "inhalation", "nu", "nas", "vg",
    # line care and irrigation -- the drug never enters the patient systemically
    "irr", "ir", "flush", "lock", "dwell", "replace",
    # compartment-local
    "ed", "it", "periphnerve", "lumbar plexus", "pl", "intrapleural",
)


def _meds_query(raw_dir: Path) -> str:
    prescriptions = _sql_path(_csv(raw_dir, "hosp", "prescriptions"))
    classes = {
        "warfarin": r"warfarin|coumadin|jantuven",
        "amiodarone": r"amiodarone|cordarone|pacerone",
        "clopidogrel": r"clopidogrel|plavix",
        "ppi": r"omeprazole|esomeprazole|pantoprazole|lansoprazole|rabeprazole|dexlansoprazole|prilosec|nexium|protonix|prevacid|aciphex",
        # AoU-HARMONISED PPI SPLIT. The AoU clopidogrel SQL does NOT treat "PPI" as one
        # exposure: it sets A on omeprazole|esomeprazole only, and it DROPS anyone
        # co-exposed to pantoprazole|lansoprazole|rabeprazole rather than letting them
        # sit in the control arm. Pooling all PPIs into one `added_class`, which is what
        # `ppi` above does, therefore makes MIMIC estimate a different exposure from AoU
        # -- and dilutes toward the null by construction, because pantoprazole is the
        # PPI this literature uses as its NEGATIVE CONTROL (negligible CYP2C19 inhibition;
        # the FDA clopidogrel label permits it while naming omeprazole/esomeprazole to
        # avoid). These two classes reproduce the AoU split exactly.
        "ppi_c19i": r"omeprazole|esomeprazole|prilosec|nexium",
        "ppi_non_c19i": r"pantoprazole|lansoprazole|rabeprazole|dexlansoprazole|protonix|prevacid|aciphex|dexilant",
        "omeprazole": r"omeprazole|prilosec",
        # H2 blockers, for the INERT CO-EXPOSURE falsification arm: acid suppression like a PPI
        # but no CYP3A inhibition, so a CYP3A-mediated interaction must NOT appear here.
        # CIMETIDINE IS DELIBERATELY EXCLUDED -- it inhibits CYP1A2/2C19/2D6/3A4 and also blocks
        # tubular creatinine secretion, so it would raise serum creatinine without any kidney
        # injury. Including it would corrupt the very endpoint the falsification is measured on.
        "h2_blocker": r"famotidine|pepcid|nizatidine|axid|ranitidine|zantac",
        "fluconazole": r"fluconazole|diflucan",
        "statin": r"atorvastatin|simvastatin|pravastatin|rosuvastatin|lovastatin|pitavastatin|fluvastatin|lipitor|zocor|crestor",
        "antibiotic": r"vancomycin|cefazolin|cefepime|ceftriaxone|cephalexin|piperacillin|tazobactam|ampicillin|amoxicillin|penicillin|meropenem|imipenem|ertapenem|ciprofloxacin|levofloxacin|azithromycin|doxycycline|metronidazole|linezolid|clindamycin|gentamicin|tobramycin",
        "antifungal": r"fluconazole|voriconazole|posaconazole|isavuconazole|itraconazole|micafungin|caspofungin|amphotericin|nystatin",
        "aspirin": r"aspirin|asa",
        "p2y12": r"clopidogrel|prasugrel|ticagrelor|plavix|effient|brilinta",
        "nsaid": r"ibuprofen|naproxen|ketorolac|diclofenac|indomethacin|celecoxib|meloxicam|toradol|motrin|advil|aleve",
        "celecoxib": r"celecoxib|celebrex",
        "diazepam": r"diazepam|valium",
        "sulfonylurea": r"glipizide|glyburide|glimepiride|glibenclamide|glucotrol|micronase|diabeta|amaryl|glynase",
        # null/controversial DDGI additions (MIMIC discovery-machinery tracks)
        "ssri": r"sertraline|fluoxetine|citalopram|escitalopram|paroxetine|fluvoxamine|zoloft|prozac|celexa|lexapro|paxil",
        "acetaminophen": r"acetaminophen|paracetamol|tylenol|ofirmev",
        "ccb": r"diltiazem|verapamil|amlodipine|nifedipine|felodipine|nicardipine|cardizem|norvasc",
        # --- WELL-ESTABLISHED PK substrate/inhibitor classes (textbook positive controls) ---
        # Victims (substrates), kept narrow so the substrate cohort is mechanistically clean.
        "tacrolimus": r"tacrolimus|prograf|envarsus|astagraf",
        "statin_cyp3a": r"simvastatin|atorvastatin|lovastatin|zocor|lipitor|mevacor",  # CYP3A4-cleared only
        "phenytoin": r"phenytoin|dilantin|fosphenytoin|cerebyx",
        "digoxin": r"digoxin|lanoxin|digitek",
        # Perpetrators (inhibitors). Split by the enzyme they actually inhibit.
        # Strong/moderate CYP3A inhibitors. Azithromycin is EXCLUDED (it is not a
        # meaningful CYP3A inhibitor) so the contrast stays mechanistic.
        "azole_cyp3a": r"voriconazole|itraconazole|posaconazole|ketoconazole|isavuconazole",
        "macrolide_cyp3a": r"clarithromycin|erythromycin|biaxin|ery-tab",
        # diltiazem/verapamil are moderate CYP3A inhibitors; the dihydropyridines are not.
        "ndhp_ccb": r"diltiazem|verapamil|cardizem|calan|verelan",
        "cyp3a_inhibitor": (r"voriconazole|itraconazole|posaconazole|ketoconazole|isavuconazole|"
                            r"clarithromycin|erythromycin|biaxin|diltiazem|verapamil|cardizem|"
                            r"fluconazole|diflucan"),
        # CYP2C9 inhibitors: fluconazole (strong), amiodarone (moderate), metronidazole,
        # and trimethoprim-sulfamethoxazole (sulfamethoxazole inhibits CYP2C9).
        "doac": r"apixaban|eliquis|rivaroxaban|xarelto|edoxaban|savaysa",
        "tmp_smx": r"sulfamethoxazole|trimethoprim|bactrim|septra|co-trimoxazole",
        "metronidazole": r"metronidazole|flagyl",
        "cyp2c9_inhibitor": (r"fluconazole|diflucan|amiodarone|cordarone|pacerone|"
                             r"metronidazole|flagyl|sulfamethoxazole|trimethoprim|bactrim|septra"),
        # --- additive-toxicity (PD) and renal-handling interactions with a lab-ascertainable endpoint ---
        "acei_arb": (r"lisinopril|enalapril|captopril|ramipril|benazepril|quinapril|"
                     r"fosinopril|perindopril|moexipril|trandolapril|zestril|prinivil|vasotec|"
                     r"losartan|valsartan|irbesartan|candesartan|olmesartan|telmisartan|"
                     r"cozaar|diovan|avapro|atacand|benicar|micardis"),
        # Potassium-sparing diuretics / MRAs: block distal K+ excretion.
        "k_sparing": r"spironolactone|eplerenone|amiloride|triamterene|aldactone|inspra|dyrenium",
        "vancomycin": r"vancomycin|vancocin|firvanq",
        # Piperacillin-tazobactam only. Piperacillin alone is not marketed in the US, so the
        # pattern is effectively Zosyn; matching bare "tazobactam" also catches ceftolozane-
        # tazobactam, which is why both stems are required to be piperacillin-flavoured.
        "pip_tazo": r"piperacillin|zosyn|tazocin",
        "aminoglycoside": r"gentamicin|tobramycin|amikacin|garamycin|nebcin",
        "loop_diuretic": r"furosemide|bumetanide|torsemide|ethacrynic|lasix|bumex|demadex",
        "thiazide": r"hydrochlorothiazide|chlorthalidone|metolazone|indapamide|hctz|zaroxolyn",
        "methotrexate": r"methotrexate|trexall|otrexup|rasuvo|rheumatrex",
        # Not an interaction partner -- a confounder. Insulin is the dominant cause of
        # inpatient hypoglycaemia, so the sulfonylurea track needs it available as a covariate
        # or the drug signal is swamped by insulin titration.
        "insulin": r"insulin|humalog|novolog|lantus|levemir|humulin|novolin|glargine|lispro|aspart|detemir",
        "fluoroquinolone": r"ciprofloxacin|levofloxacin|moxifloxacin|ofloxacin|cipro|levaquin|avelox",
        "amphotericin": r"amphotericin|ambisome|abelcet",
        # Broad gram-negative cover WITHOUT a nephrotoxic mechanism. This is the active
        # comparator for the vancomycin + aminoglycoside track: these agents sit at the same
        # clinical decision point -- "what do I add to vancomycin for gram-negative cover?" --
        # so the exposed arm is selected on the same acuity, but none of them injures the
        # proximal tubule.
        #
        # PIPERACILLIN-TAZOBACTAM IS DELIBERATELY EXCLUDED. Vancomycin + pip-tazo nephrotoxicity
        # is one of the best-replicated combinations in the modern literature, so including it
        # would put a real nephrotoxic pair inside the arm that is supposed to be inert.
        # Ceftriaxone is excluded too (crystal nephropathy), and amphotericin obviously.
        "nonnephrotoxic_gramneg": (r"cefepime|maxipime|meropenem|merrem|aztreonam|azactam|"
                                   r"ertapenem|invanz|imipenem|primaxin|ceftazidime|fortaz|tazicef"),
        # ------------------------------------------------------------------------------
        # NULL / DISCOVERY DDGI CLASSES.
        #
        # These exist to test pairs that are either documented as having NO clinically
        # significant interaction, or that have never been studied at all -- the two classes
        # where a genotype stratum can hide behind a population-average null. Each is a
        # single ingredient rather than a therapeutic class, because a class-level exposure
        # averages over drugs with different fractions metabolised by the gene in question
        # and so dilutes exactly the effect being looked for.
        # ------------------------------------------------------------------------------
        "bupropion": r"bupropion|wellbutrin|zyban|aplenzin|forfivo",
        "lorazepam": r"lorazepam|ativan",
        "valproate": r"valproate|valproic|divalproex|depakote|depakene",
        "montelukast": r"montelukast|singulair",
        "hydralazine": r"hydralazine|apresoline|bidil",
        "olanzapine": r"olanzapine|zyprexa",
        "ciprofloxacin": r"ciprofloxacin|cipro\b",
        "metformin": r"metformin|glucophage|fortamet|riomet|glumetza",
        "morphine": r"morphine|ms contin|msir|roxanol|duramorph|infumorph",
        "quetiapine": r"quetiapine|seroquel",
        "carbamazepine": r"carbamazepine|tegretol|carbatrol|equetro|epitol",
        "gemfibrozil": r"gemfibrozil|lopid",
        "fenofibrate": r"fenofibrate|tricor|lipofen|fenoglide|antara|lofibra",
        "rosuvastatin": r"rosuvastatin|crestor",
        "pravastatin": r"pravastatin|pravachol",
        "atorvastatin": r"atorvastatin|lipitor",
        "simvastatin": r"simvastatin|zocor",
        "ticagrelor": r"ticagrelor|brilinta",
        "clopidogrel_only": r"clopidogrel|plavix",
        "apixaban": r"apixaban|eliquis",
        "carvedilol": r"carvedilol|coreg",
        "metoprolol": r"metoprolol|lopressor|toprol",
        "spironolactone": r"spironolactone|aldactone",
        "isoniazid": r"isoniazid|\binh\b",
        "azathioprine": r"azathioprine|imuran|azasan",
        "allopurinol": r"allopurinol|zyloprim|aloprim",
        "duloxetine": r"duloxetine|cymbalta",
        "cyclosporine": r"cyclosporine|neoral|sandimmune|gengraf",
        "lithium": r"lithium|lithobid|eskalith",
        "levothyroxine": r"levothyroxine|synthroid|levoxyl|unithroid",
        "amiodarone_only": r"amiodarone|cordarone|pacerone|nexterone",
        # Fluoroquinolones split by CYP1A2 potency: ciprofloxacin is a STRONG CYP1A2
        # inhibitor, levofloxacin and moxifloxacin are not. Pooling them into one
        # "fluoroquinolone" class is the standard way a real CYP1A2 signal gets diluted
        # to null, so the non-inhibiting members are kept as a separate ACTIVE COMPARATOR:
        # same infection, same acuity selection, no CYP1A2 inhibition.
        "fq_non1a2": r"levofloxacin|levaquin|moxifloxacin|avelox|ofloxacin",
        "ibuprofen": r"ibuprofen|motrin|advil|caldolor",
        "cyp2c19_inhibitor": (r"fluvoxamine|luvox|fluoxetine|prozac|sarafem|fluconazole|diflucan|"
                              r"voriconazole|vfend|cimetidine|tagamet|ticlopidine|ticlid|esomeprazole|nexium"),
        # PPI-FREE CYP2C19 inhibitor class. The class above contains esomeprazole, which is
        # itself a proton pump inhibitor -- so on any track whose SUBSTRATE is "ppi", a patient
        # taking pantoprazole plus esomeprazole was being counted as inhibitor-exposed when
        # they were simply on two PPIs. That is 1,243 MIMIC admissions of pure non-contrast in
        # the exposed arm. Substrate and perpetrator must never share a drug class.
        "cyp2c19_inhibitor_nonppi": (r"fluvoxamine|luvox|fluoxetine|prozac|sarafem|fluconazole|diflucan|"
                                     r"voriconazole|vfend|cimetidine|tagamet|ticlopidine|ticlid|"
                                     r"modafinil|provigil|felbamate|felbatol|chloramphenicol"),
        # P-glycoprotein inhibitors, split by how well recognised the digoxin
        # interaction is. The classic set is on every label and in every compendium, so
        # it is the POSITIVE CONTROL for the ABCB1 axis; the novel set consists of P-gp
        # inhibitors that are NOT flagged against digoxin, which is where a discovery
        # can still live. Spironolactone is deliberately in NEITHER: it cross-reacts
        # with the digoxin immunoassay, so it would raise the measured level without
        # raising the drug level, corrupting the endpoint itself.
        "pgp_inh_classic": (r"amiodarone|cordarone|pacerone|nexterone|dronedarone|multaq|"
                            r"verapamil|calan|verelan|isoptin|quinidine|clarithromycin|biaxin|"
                            r"itraconazole|sporanox|ketoconazole|nizoral|ritonavir|norvir|"
                            r"cyclosporine|neoral|sandimmune|gengraf"),
        "pgp_inh_novel": r"carvedilol|coreg|ticagrelor|brilinta|ranolazine|ranexa|azithromycin|zithromax",
        # Carbapenems: the valproate + carbapenem interaction drops valproate levels by
        # 60-90% within 24 h and is one of the most dramatic in inpatient medicine.
        # Included as the mechanistic anchor for the UGT/valproate axis.
        "carbapenem": r"meropenem|merrem|ertapenem|invanz|imipenem|primaxin|doripenem",
        "thiazide_only": r"hydrochlorothiazide|chlorthalidone|metolazone|indapamide|hctz|zaroxolyn",
        "trimethoprim_any": r"trimethoprim|sulfamethoxazole|bactrim|septra|primsol|co-trimoxazole",
        # ------------------------------------------------------------------------------
        # CYP2C19 SUBSTRATE-DEPENDENCE LADDER.
        #
        # The three classes below are the SAME drug class (SSRI), the same indication and the
        # same prescribing context, ordered by how much of their clearance runs through
        # CYP2C19. Adding one CYP2C19-inhibiting perpetrator (a PPI) to each gives a
        # mechanistic dose-response across substrates rather than a single contrast: if the
        # effect grows with CYP2C19 dependence, that ordering is hard for a confounder to
        # mimic, because the confounding structure of "SSRI plus PPI" is essentially the same
        # in all three.
        #
        #   ssri_c19_high  citalopram / escitalopram -- CYP2C19-dominant, and the FDA already
        #                  caps citalopram at 20 mg for patients on a CYP2C19 inhibitor
        #   sertraline_only  intermediate; CYP2C19 contributes but 2B6/2C9/3A4 share the load
        #   ssri_c19_low   fluoxetine / paroxetine -- CYP2D6-dominant, effectively
        #                  CYP2C19-independent, so this is the NEGATIVE-MECHANISM arm
        # ------------------------------------------------------------------------------
        "ssri_c19_high": r"citalopram|celexa|escitalopram|lexapro",
        "sertraline_only": r"sertraline|zoloft",
        "ssri_c19_low": r"fluoxetine|prozac|sarafem|paroxetine|paxil|pexeva",
        "citalopram_only": r"\bcitalopram|celexa",
        "cyclophosphamide": r"cyclophosphamide|cytoxan|neosar",
        "amitriptyline": r"amitriptyline|elavil|amitid",
        "loperamide": r"loperamide|imodium",
        # Rabeprazole is the CYP2C19-INDEPENDENT PPI (largely non-enzymatic reduction) and
        # would be the ideal active comparator for a CYP2C19-mediated PPI effect. It is kept
        # here for completeness but it is NOT usable in MIMIC: only 59 admissions carry it.
        "rabeprazole": r"rabeprazole|aciphex",
        "voriconazole": r"voriconazole|vfend",
        # CYP2C8 inhibitors, pooled to buy exposed events -- the single-perpetrator ibuprofen
        # tracks both failed the event gate (38 and 22 exposed events against a threshold of
        # 40). CLOPIDOGREL IS DELIBERATELY EXCLUDED even though it is the other strong clinical
        # CYP2C8 inhibitor: it causes GI bleeding through its own antiplatelet action, so
        # including it would put a drug that independently produces the endpoint inside the
        # exposed arm and the contrast would no longer isolate CYP2C8 inhibition. Gemfibrozil
        # and trimethoprim have no independent bleeding or nephrotoxic mechanism.
        # CYP2C19-INHIBITING vs NON-INHIBITING SSRIs, for the clopidogrel loss-of-efficacy
        # question. This split is the published study's own comparator and it is the reason
        # the design is clean: both arms are SSRIs, both are prescribed for depression after
        # an acute coronary syndrome, both carry the same adherence and severity confounding
        # -- only the CYP2C19 inhibition differs. Paroxetine sits in the NON-inhibiting arm
        # because it is a CYP2D6 inhibitor, not a CYP2C19 one.
        "ssri_c19_inhibiting": r"fluvoxamine|luvox|fluoxetine|prozac|sarafem",
        "ssri_c19_noninhibiting": r"sertraline|zoloft|\bcitalopram|celexa|escitalopram|lexapro|paroxetine|paxil|pexeva",
        "hydroxychloroquine": r"hydroxychloroquine|plaquenil",
        # CYP2C19 INDUCERS -- the efficacy-loss direction, which is systematically
        # under-studied because pharmacovigilance looks for toxicity from accumulation,
        # not for failure from induction. An induced normal metaboliser is phenotypically
        # a rapid metaboliser, and rapid-metaboliser status is an ESTABLISHED risk factor
        # for PPI refractoriness -- so the drug-gene half of this is already known and
        # only the drug-drug half is missing.
        # ACTIVE COMPARATOR for the CYP2C19-inducer track. Levetiracetam and lacosamide are
        # anticonvulsants with essentially no CYP induction -- levetiracetam is renally cleared
        # after non-CYP hydrolysis -- so this arm holds the neurological indication, the
        # critical-illness acuity and the stress-ulcer risk fixed while removing the enzyme
        # induction. Without it, the inducer track measures "who is sick enough to need an
        # anticonvulsant" and the confounding runs in the same direction as the hypothesis.
        "anticonvulsant_noninducing": r"levetiracetam|keppra|lacosamide|vimpat|brivaracetam|briviact",
        "cyp2c19_inducer": (r"rifampin|rifampicin|rifadin|rimactane|rifabutin|mycobutin|"
                            r"carbamazepine|tegretol|carbatrol|equetro|epitol|"
                            r"phenytoin|dilantin|fosphenytoin|cerebyx|"
                            r"phenobarbital|luminal|primidone|mysoline"),
        "cyp2c8_inhibitor": (r"gemfibrozil|lopid|trimethoprim|sulfamethoxazole|bactrim|septra|"
                             r"primsol|co-trimoxazole"),
    }
    selects = []
    for drug_class, pattern in classes.items():
        selects.append(
            f"""
            SELECT
                subject_id::BIGINT AS subject_id,
                hadm_id::BIGINT AS hadm_id,
                try_cast(starttime AS TIMESTAMP) AS starttime,
                try_cast(stoptime AS TIMESTAMP) AS stoptime,
                drug,
                drug_lower,
                route,
                order_provider_id,
                '{drug_class}' AS drug_class
            FROM rx
            WHERE regexp_matches(drug_lower, '{pattern}')
              AND try_cast(starttime AS TIMESTAMP) IS NOT NULL
              AND hadm_id IS NOT NULL
            """
        )
    non_systemic = ", ".join(f"'{r}'" for r in NON_SYSTEMIC_ROUTES)
    return f"""
        WITH rx AS MATERIALIZED (
            SELECT
                subject_id,
                hadm_id,
                starttime,
                stoptime,
                drug,
                lower(coalesce(drug, '')) AS drug_lower,
                route,
                order_provider_id
            FROM read_csv_auto('{prescriptions}', header=true)
            WHERE hadm_id IS NOT NULL
              -- Systemic administrations only; see NON_SYSTEMIC_ROUTES. A NULL route is KEPT,
              -- because a missing value is not evidence of a local route and dropping it would
              -- lose real exposures.
              AND (route IS NULL OR lower(trim(route)) NOT IN ({non_systemic}))
        )
        {" UNION ALL ".join(selects)}
    """


def _diagnosis_query(raw_dir: Path) -> str:
    diagnoses = _sql_path(_csv(raw_dir, "hosp", "diagnoses_icd"))
    bleeding = """
        (
          (icd_version = 10 AND (
             code LIKE 'I60%' OR code LIKE 'I61%' OR code LIKE 'I62%' OR
             code LIKE 'K920%' OR code LIKE 'K921%' OR code LIKE 'K922%' OR
             regexp_matches(code, '^K2[5-8][0246]') OR
             code LIKE 'D62%' OR code LIKE 'R58%'
          ))
          OR
          (icd_version = 9 AND (
             code LIKE '430%' OR code LIKE '431%' OR code LIKE '432%' OR
             code LIKE '578%' OR regexp_matches(code, '^53[1-4][0246]') OR
             code LIKE '2851%'
          ))
        )
    """
    myopathy = """
        (
          (icd_version = 10 AND (
             code LIKE 'M6282%' OR code LIKE 'G72%' OR code LIKE 'M60%' OR code LIKE 'M791%'
          ))
          OR
          (icd_version = 9 AND (
             code LIKE '72888%' OR code LIKE '359%' OR code LIKE '7291%'
          ))
        )
    """
    mace = """
        (
          (icd_version = 10 AND (
             code LIKE 'I21%' OR code LIKE 'I22%' OR code LIKE 'I252%' OR
             code LIKE 'I63%' OR code LIKE 'I64%' OR code LIKE 'G45%'
          ))
          OR
          (icd_version = 9 AND (
             code LIKE '410%' OR code LIKE '412%' OR
             code LIKE '433%' OR code LIKE '434%' OR code LIKE '436%'
          ))
        )
    """
    # EXTENDED MACE -- the VUMC-aligned outcome set, kept SEPARATE from `mace` so any change
    # in the estimate is attributable to the definition rather than confounded with it.
    #
    # The VUMC clopidogrel track matches SNOMED concept names on
    #     myocardial infarct | stent thrombosis | cerebral infarct | stroke
    #     | acute coronary | unstable angina | in-stent
    # so it counts three presentations that `mace` above does not: UNSTABLE ANGINA, ACUTE
    # CORONARY SYNDROME short of infarction, and STENT THROMBOSIS. That omission is not
    # cosmetic for this particular interaction -- stent thrombosis is the most direct
    # phenotype of clopidogrel failure, and if a PPI blunts clopidogrel activation it is the
    # first thing that should appear. Counting MI and stroke only means the MIMIC endpoint
    # cannot see the event the mechanism predicts most sharply.
    #
    #   I20.0  / 411.1   unstable angina (ICD-9 "intermediate coronary syndrome")
    #   I24.0  / 411.81  acute coronary thrombosis / occlusion NOT resulting in infarction
    #   I24.8            other acute ischaemic heart disease
    #   T82.8x / 996.72  complications of cardiac prosthetic devices -- T82.855 stenosis of
    #                    coronary stent, T82.867 thrombosis of cardiac device; the ICD-9
    #                    analogue 996.72 is broader and will admit some non-stent device
    #                    complications, which is a known and deliberate cost of covering
    #                    stent thrombosis at all in the ICD-9 era.
    #
    # NOTE the pre-existing weakness this inherits: I25.2 / 412 are OLD myocardial infarction,
    # i.e. HISTORY codes. A patient whose later admission carries "old MI" is counted as
    # having had an event even though the infarct predates index. That is already true of
    # `mace` and is left untouched here so the two sets differ in exactly one respect.
    mace_ext = """
        (
          (icd_version = 10 AND (
             code LIKE 'I21%' OR code LIKE 'I22%' OR code LIKE 'I252%' OR
             code LIKE 'I63%' OR code LIKE 'I64%' OR code LIKE 'G45%' OR
             code LIKE 'I200%' OR code LIKE 'I240%' OR code LIKE 'I248%' OR
             code LIKE 'T828%'
          ))
          OR
          (icd_version = 9 AND (
             code LIKE '410%' OR code LIKE '412%' OR
             code LIKE '433%' OR code LIKE '434%' OR code LIKE '436%' OR
             code LIKE '4111%' OR code LIKE '41181%' OR code LIKE '99672%'
          ))
        )
    """
    hypertension = """
        ((icd_version = 10 AND regexp_matches(code, '^I1[0-6]')) OR
         (icd_version = 9 AND regexp_matches(code, '^40[1-5]')))
    """
    diabetes = "((icd_version = 10 AND regexp_matches(code, '^E1[0-4]')) OR (icd_version = 9 AND code LIKE '250%'))"
    # CHRONIC kidney disease -- used as a COVARIATE (comorbidity), never as an acute outcome.
    renal = "((icd_version = 10 AND (code LIKE 'N18%' OR code LIKE 'N19%')) OR (icd_version = 9 AND (code LIKE '585%' OR code LIKE '586%')))"
    # ACUTE kidney injury -- the incident event a nephrotoxic interaction actually causes.
    # Keeping these separate matters: N18/585 is PREVALENT chronic disease, so using it as an
    # outcome measures who ALREADY has CKD (observed control-arm "event" rate 76% at 10 days),
    # not who was harmed. AKI is N17 (ICD-10) / 584 (ICD-9).
    aki = "((icd_version = 10 AND code LIKE 'N17%') OR (icd_version = 9 AND code LIKE '584%'))"
    liver = "((icd_version = 10 AND regexp_matches(code, '^K7[0-7]')) OR (icd_version = 9 AND (code LIKE '571%' OR code LIKE '572%')))"
    stroke = "((icd_version = 10 AND (code LIKE 'I63%' OR code LIKE 'I64%' OR code LIKE 'G45%')) OR (icd_version = 9 AND (code LIKE '433%' OR code LIKE '434%' OR code LIKE '436%')))"
    heart_failure = "((icd_version = 10 AND code LIKE 'I50%') OR (icd_version = 9 AND code LIKE '428%'))"
    vascular = "((icd_version = 10 AND (code LIKE 'I70%' OR code LIKE 'I71%' OR code LIKE 'I73%' OR code LIKE 'I25%')) OR (icd_version = 9 AND (code LIKE '440%' OR code LIKE '441%' OR code LIKE '443%' OR regexp_matches(code, '^41[0-4]'))))"
    afib = "((icd_version = 10 AND code LIKE 'I48%') OR (icd_version = 9 AND code LIKE '42731%'))"
    alcohol = "((icd_version = 10 AND (code LIKE 'F10%' OR code LIKE 'K70%')) OR (icd_version = 9 AND (code LIKE '303%' OR code LIKE '3050%')))"
    fracture_fall = """
        (
          (icd_version = 10 AND (
             regexp_matches(code, '^S(02|12|22|32|42|52|62|72|82|92)') OR
             regexp_matches(code, '^W0[0-9]')
          ))
          OR
          (icd_version = 9 AND (
             regexp_matches(code, '^8[0-2][0-9]') OR
             regexp_matches(code, '^E88[0-8]')
          ))
        )
    """
    hypoglycemia = "((icd_version = 10 AND regexp_matches(code, '^E16[012]')) OR (icd_version = 9 AND regexp_matches(code, '^251[012]')))"
    pneumonia = "((icd_version = 10 AND regexp_matches(code, '^J1[2-8]')) OR (icd_version = 9 AND regexp_matches(code, '^48[0-6]')))"
    uti = "((icd_version = 10 AND code LIKE 'N39%') OR (icd_version = 9 AND code LIKE '5990%'))"
    # ---- null/discovery-track diagnosis flags ------------------------------------------
    # Each is deliberately narrow. The lesson from dx_renal (N18 chronic kidney disease used
    # where dx_aki was meant) is that a broad code family turns a PREVALENT comorbidity into
    # an apparent event: the control arm showed a 76% event rate, which was its comorbidity
    # prevalence, not harm. So: acute presentations only, and no "history of" codes.
    #
    # These are hospital diagnoses and therefore carry NO timestamp -- they are placed at
    # discharge. They are usable as covariates and as prevalent-event exclusions in any
    # track; they are only usable as OUTCOMES where the two arms have comparable lengths of
    # stay, which must be checked per track.
    seizure = """
        (
          (icd_version = 10 AND (
             code LIKE 'G40%' OR code LIKE 'G41%' OR code LIKE 'R560%' OR code LIKE 'R561%' OR code LIKE 'R569%'
          ))
          OR
          (icd_version = 9 AND (
             code LIKE '345%' OR code LIKE '7803%'
          ))
        )
    """
    # Delirium / acute encephalopathy. F05 (delirium not induced by alcohol) plus G93.4
    # (encephalopathy, unspecified) and the drug-induced-delirium code.
    delirium = """
        (
          (icd_version = 10 AND (
             code LIKE 'F05%' OR code LIKE 'G934%' OR code LIKE 'R410%' OR code LIKE 'F19921%'
          ))
          OR
          (icd_version = 9 AND (
             code LIKE '2930%' OR code LIKE '2931%' OR code LIKE '3481%' OR code LIKE '34831%'
          ))
        )
    """
    lactic_acidosis = """
        (
          (icd_version = 10 AND code LIKE 'E872%')
          OR
          (icd_version = 9 AND code LIKE '2762%')
        )
    """
    # Drug-induced lupus specifically (M32.0), not systemic lupus (M32.1/M32.9) -- the
    # hydralazine/procainamide/NAT2 endpoint. Rare, so expect a small event count.
    drug_lupus = """
        (
          (icd_version = 10 AND code LIKE 'M320%')
          OR
          (icd_version = 9 AND code LIKE '71000%')
        )
    """
    hyponatremia = """
        (
          (icd_version = 10 AND code LIKE 'E871%')
          OR
          (icd_version = 9 AND code LIKE '2761%')
        )
    """
    # Poisoning-by-cardiac-glycoside codes: the coded form of digoxin toxicity. Kept
    # separate from the digoxin_level_high lab endpoint so the two can cross-check --
    # a lab-defined event with no coded counterpart is a different claim from one with.
    digoxin_toxicity = """
        (
          (icd_version = 10 AND (code LIKE 'T461X%' OR code LIKE 'T460X%'))
          OR
          (icd_version = 9 AND (code LIKE '9721%' OR code LIKE 'E9421%'))
        )
    """
    # Serotonin syndrome / neuroleptic malignant syndrome, for the psychotropic tracks.
    serotonin_nms = """
        (
          (icd_version = 10 AND (code LIKE 'G210%' OR code LIKE 'T434%' OR code LIKE 'T502%'))
          OR
          (icd_version = 9 AND (code LIKE '3331%' OR code LIKE '9693%'))
        )
    """
    rhabdomyolysis = """
        (
          (icd_version = 10 AND (code LIKE 'M6282%' OR code LIKE 'T795%'))
          OR
          (icd_version = 9 AND code LIKE '72888%')
        )
    """
    return f"""
        WITH dx AS (
            SELECT
                subject_id::BIGINT AS subject_id,
                hadm_id::BIGINT AS hadm_id,
                icd_version::INTEGER AS icd_version,
                upper(replace(icd_code, '.', '')) AS code
            FROM read_csv_auto('{diagnoses}', header=true)
            WHERE hadm_id IS NOT NULL
        )
        SELECT
            subject_id,
            hadm_id,
            max(CASE WHEN {bleeding} THEN 1 ELSE 0 END) AS dx_bleeding,
            max(CASE WHEN {myopathy} THEN 1 ELSE 0 END) AS dx_myopathy,
            max(CASE WHEN {mace} THEN 1 ELSE 0 END) AS dx_mace,
            max(CASE WHEN {mace_ext} THEN 1 ELSE 0 END) AS dx_mace_ext,
            max(CASE WHEN {hypertension} THEN 1 ELSE 0 END) AS dx_hypertension,
            max(CASE WHEN {diabetes} THEN 1 ELSE 0 END) AS dx_diabetes,
            max(CASE WHEN {renal} THEN 1 ELSE 0 END) AS dx_renal,
            max(CASE WHEN {aki} THEN 1 ELSE 0 END) AS dx_aki,
            max(CASE WHEN {liver} THEN 1 ELSE 0 END) AS dx_liver,
            max(CASE WHEN {stroke} THEN 1 ELSE 0 END) AS dx_stroke,
            max(CASE WHEN {heart_failure} THEN 1 ELSE 0 END) AS dx_heart_failure,
            max(CASE WHEN {vascular} THEN 1 ELSE 0 END) AS dx_vascular,
            max(CASE WHEN {afib} THEN 1 ELSE 0 END) AS dx_afib,
            max(CASE WHEN {alcohol} THEN 1 ELSE 0 END) AS dx_alcohol,
            max(CASE WHEN ((icd_version = 10 AND (code LIKE 'I21%' OR code LIKE 'I22%' OR code LIKE 'I252%')) OR (icd_version = 9 AND (code LIKE '410%' OR code LIKE '412%'))) THEN 1 ELSE 0 END) AS dx_mi,
            max(CASE WHEN {fracture_fall} THEN 1 ELSE 0 END) AS dx_fracture_fall,
            max(CASE WHEN {hypoglycemia} THEN 1 ELSE 0 END) AS dx_hypoglycemia,
            max(CASE WHEN {pneumonia} THEN 1 ELSE 0 END) AS dx_pneumonia,
            max(CASE WHEN {uti} THEN 1 ELSE 0 END) AS dx_uti,
            max(CASE WHEN {seizure} THEN 1 ELSE 0 END) AS dx_seizure,
            max(CASE WHEN {delirium} THEN 1 ELSE 0 END) AS dx_delirium,
            max(CASE WHEN {lactic_acidosis} THEN 1 ELSE 0 END) AS dx_lactic_acidosis,
            max(CASE WHEN {drug_lupus} THEN 1 ELSE 0 END) AS dx_drug_lupus,
            max(CASE WHEN {hyponatremia} THEN 1 ELSE 0 END) AS dx_hyponatremia,
            max(CASE WHEN {digoxin_toxicity} THEN 1 ELSE 0 END) AS dx_digoxin_toxicity,
            max(CASE WHEN {serotonin_nms} THEN 1 ELSE 0 END) AS dx_serotonin_nms,
            max(CASE WHEN {rhabdomyolysis} THEN 1 ELSE 0 END) AS dx_rhabdomyolysis
        FROM dx
        GROUP BY subject_id, hadm_id
    """


def _labs_query(raw_dir: Path) -> str:
    labevents = _sql_path(_csv(raw_dir, "hosp", "labevents"))
    cases = []
    itemids: list[str] = []
    for lab_name, ids in LAB_ITEMIDS.items():
        id_list = ", ".join(str(x) for x in ids)
        cases.append(f"WHEN itemid::INTEGER IN ({id_list}) THEN '{lab_name}'")
        itemids.extend(str(x) for x in ids)
    return f"""
        SELECT
            subject_id::BIGINT AS subject_id,
            hadm_id::BIGINT AS hadm_id,
            try_cast(charttime AS TIMESTAMP) AS charttime,
            itemid::INTEGER AS itemid,
            CASE {' '.join(cases)} END AS lab_name,
            try_cast(valuenum AS DOUBLE) AS valuenum
        FROM read_csv_auto('{labevents}', header=true)
        WHERE hadm_id IS NOT NULL
          AND itemid::INTEGER IN ({", ".join(itemids)})
          AND try_cast(valuenum AS DOUBLE) IS NOT NULL
          AND try_cast(charttime AS TIMESTAMP) IS NOT NULL
    """


def main() -> int:
    import argparse

    from cpf.paths import CPF_ROOT, resolve_mimic_raw
    ap = argparse.ArgumentParser(description="Build the four derived MIMIC-IV tables the AF cohort builder reads.")
    ap.add_argument("--raw", default=None, help="MIMIC-IV 3.1 directory holding hosp/ (default: $CPF_MIMIC_RAW or data/mimiciv/3.1)")
    ap.add_argument("--out", default=None, help="output directory (default: $CPF_MIMIC_DERIVED or data/mimiciv/derived)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rebuild", action="store_true", help="rebuild tables that already exist")
    args = ap.parse_args()
    raw = Path(args.raw) if args.raw else resolve_mimic_raw()
    if raw is None or not (raw / "hosp").is_dir():
        raise SystemExit("MIMIC-IV hosp/ not found: pass --raw or set CPF_MIMIC_RAW")
    out = Path(args.out or os.environ.get("CPF_MIMIC_DERIVED") or CPF_ROOT / "data" / "mimiciv" / "derived")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for name, p in _ensure_cache(raw, out, threads=int(args.threads), rebuild=bool(args.rebuild)).items():
        print(f"{name:5s} {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
