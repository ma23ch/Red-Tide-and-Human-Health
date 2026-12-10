"""Respiratory ZIP-quarter analysis for the Florida Gulf Coast, 2013–2023.

Open in Spyder and press F5 to run the 10 km ED DLNM. During an audit or
fit, missing shoreline or bloom files are restored with the bundled-input
installer. Set ACTION = "audit" to check model eligibility before fitting.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from respiratory_health_counts import (
    ALL_PATIENT_RELATIVE, SELECTED_RELATIVE, EXTRACTION_RELATIVE, RESPIRATORY,
    read_aggregate_health, selected_count_path, write_health_source_audits,
)
from respiratory_wind_inputs import WIND_DAY_FILE, describe_wind_input
from shoreline_exposure import BANDS_KM, COAST_DISTANCE, DISTANCES, band_folder, validate_shoreline_preparation
from respiratory_file_paths import ZIP_GEOGRAPHY_FOLDER, geography_inventory
from respiratory_study_inputs import (
    DISEASE_CODE_WORKBOOK, PACKAGED_DATA, PRISM_RELATIVE, RESPIRATORY_WORKBOOKS,
    STUDY_COHORT_FILENAME, STUDY_SOURCE_ZIP_COUNT,
    find_cohort, find_denominators,
    find_disease_code_workbook, find_health_workbook, find_input, find_study_zips,
    load_study_cohort,
)

SETTING = "ED"
MODEL = "DLNM"

DATA = Path(os.environ.get("RED_TIDE_DATA_ROOT", (Path.home() / "Red Tide" / "Data")))
HEALTH_FOLDER = DATA / "FDOH Data" / "Final Redtide Related Diseases 1118"
RESULTS = DATA / "ML Models"
# Temporary deduplication storage. Override to an approved local path if needed.
DEDUP_TEMP_DIR = os.environ.get("RED_TIDE_DEDUP_TEMP_DIR")
WORKBOOK = HEALTH_FOLDER / RESPIRATORY_WORKBOOKS[SETTING]
SHEET_PATTERN = r"RedTide_Selected(?:_[0-9]+)?"
ACTION = "run"  # inspect, audit, or run
PROFILE = "selected_extract"  # selected_extract (exploratory) or principal
PRINCIPAL_COVERAGE_CONFIRMED = False  # Confirm capture from full source records.
SETTING_ELIGIBILITY_CONFIRMED = False  # Confirm ED or acute IN filtering upstream.
PRINCIPAL_COLUMN = None  # Use verified header if the automatic aliases do not match.
IN_ACUTE_ELIGIBLE_COLUMN = None  # Optional source column with 1/0 acute eligibility.
ICD_COLUMN = None  # Optional explicit ICD version header. Otherwise use reporting quarter.
CLINICAL_CODES = HEALTH_FOLDER / "References" / "Respiratory_Principal_Code_List.csv"
CLINICAL_WORKBOOK_APPROVED = False  # Only for the reviewed setting-specific XLSX code list.
# Optional override. The default uses a separate coverage file for each outcome definition.
REPORTING = None
USE_SELECTED_ZIP_QUARTER_CSV = True  # False restores workbook-based selected extraction.
ALL_PATIENT_COUNTS = DATA / ALL_PATIENT_RELATIVE
SELECTED_RECORD_COUNTS = DATA / SELECTED_RELATIVE
QUARTERLY_EXTRACTION_REPORT = HEALTH_FOLDER / EXTRACTION_RELATIVE
STUDY_ZIPS = DATA / "County" / "StudyCounties" / "StudyZips.csv"
COHORT = STUDY_ZIPS.parent / STUDY_COHORT_FILENAME
EXTRACTED_DISEASES = DATA / "FDOH Data" / "Extracted Diseases 1123"
DENOMINATORS = EXTRACTED_DISEASES / "FDOH_Study_ZIP_Quarter_Denominators_2013_2023.xlsx"
DISEASE_WORKBOOK = EXTRACTED_DISEASES / DISEASE_CODE_WORKBOOK
DENOMINATOR_SHEET = "Quarterly denominators"
SCREEN = "whole_zcta_11yr_candidate"  # or a verified denominator_approved flag
COMBINED_ENV = DATA / "Filtered Data" / "Respiratory_ZIP_Quarter_Covariates.csv"
EXPOSURE = DATA / "Filtered Data" / "Bloom_Wind_ZIP_Quarter.csv"
SHORELINE_BAND_KM = 20  # 5, 10, or 20 km from the Gulf shoreline. None enables the legacy workflow.
DAILY_BLOOM = DATA / "Red Tide Bloom Data" / "Bloom_ZIP_Day.csv"
DAILY_WIND = DATA / "Wind Data" / WIND_DAY_FILE
PRISM = DATA / PRISM_RELATIVE
USE_REVIEWED_PRECOMPUTED_EXPOSURES = False  # Enable only for population-centroid-linked tables.
EXPECTED_ZIPS = STUDY_SOURCE_ZIP_COUNT  # Before denominator and exposure screening.
START_OUTCOME_YEAR = 2013
END_OUTCOME_YEAR = 2023
EXCLUDE_PANDEMIC = False  # DLNM sensitivity option. Exposure history is kept for all years.
MIN_BLOOM_DAYS = 1  # Study eligibility threshold. Increase for sensitivity analysis.
THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
WRITE_PREDICTIONS = False  # Enable only for an approved output location.
WIND_SENSITIVITY = True
DLNM_EXTRA_ADJUSTERS = []  # Optional sensitivity. Example: ["ozone_ppb", "pm25_ug_m3"].
ZIP = "residence_zip"
COUNTY = "county_fips"
TIME = ["year", "quarter"]
KEY = [ZIP, *TIME]
POP = "quarter_person_years_estimate"
BLOOM = "bloom_log_cells"
Y = "encounters"
STUDY_COUNTIES = {
    "12005", "12015", "12017", "12021", "12029", "12033", "12037", "12045",
    "12053", "12057", "12065", "12081", "12087", "12091", "12101", "12103",
    "12113", "12115", "12123", "12129", "12131", "12071", "12075",
}
TRUE_FLAGS = {"1", "1.0", "true", "yes", "y"}
FALSE_FLAGS = {"0", "0.0", "false", "no", "n"}
CLIMATE = ["temp_c", "precip_mm"]
OPTIONAL = [
    (DATA / "Demographic Data" / "Demographics_ZIP_Year.csv", [ZIP, "year"],
     ["pct_age65", "pct_female", "pct_hispanic", "pct_poverty"]),
    (DATA / "Ozone" / "Ozone_ZIP_Quarter.csv", KEY, ["ozone_ppb", "ozone_days"]),
    (DATA / "PM2.5" / "PM25_ZIP_Quarter.csv", KEY, ["pm25_ug_m3", "pm25_days"]),
    (DATA / "Sanitation Data" / "Sanitation_County_Quarter.csv", [COUNTY, *TIME], ["sanitation"]),
    (DATA / "Sanitation Data" / "Sanitation_ZIP_Static.csv", [ZIP], ["sanitation"]),
    (DATA / "Filtered Data" / "Viral_State_Quarter.csv", TIME, ["influenza_pct", "rsv_pct"]),
]
NUMERIC = list(dict.fromkeys([*CLIMATE, BLOOM, "bloom_sample_days", "bloom_paired_days",
    "bloom_onshore", "onshore_wind_ms", "wind_speed_ms", "wind_days",
    *[field for _, _, fields in OPTIONAL for field in fields]]))
ALIASES = {
    "zip": ("ZIPCODE", "ZIP_CODE", "RESIDENCE_ZIP"),
    "year": ("YEAR", "REPORTING_YEAR", "DISCHARGE_YEAR"),
    "quarter": ("QTR", "QUARTER", "DISCHARGE_QUARTER"),
    "id": ("SYS_RECID", "SYSRECID", "RECORD_ID"),
    "service": ("TYPE_SERV", "TYPESERV", "SERVICE_TYPE"),
    "version": ("RT_ICD_VERSION",),
    "extract_setting": ("RT_SETTING",),
    "extract_role": ("RT_MAIN_DIAG_FIELD",),
    "extract_resp": ("RT_REDTIDE_Respiratory_MAIN",),
    "principal": ("PRINCIPAL_DIAGNOSIS", "PRINCIPAL_DIAG", "PRINDIAG", "PRI_DIAG", "PRINC_DIAG",
                  "PRINDX", "PDX", "PRNCPAL_DGNS_CD", "PRINCDIAG", "DIAG1"),
}


def code(value, width, label):
    raw = re.sub(r"\.0+$", "", str(value).strip())
    if not re.fullmatch(rf"[0-9]{{1,{width}}}", raw):
        raise ValueError(f"Invalid {label} code.")
    return raw.zfill(width)


def valid_zip(value):
    try:
        value = code(value, 5, "ZIP")
        return None if value.startswith("00") else value
    except ValueError:
        return None


def flag(value, label, allow_missing=True):
    if pd.isna(value) or not str(value).strip():
        if allow_missing:
            return False
        raise ValueError(f"{label}: blank status where an explicit flag is required.")
    raw = str(value).strip().lower()
    if raw in TRUE_FLAGS:
        return True
    if raw in FALSE_FLAGS:
        return False
    raise ValueError(f"{label}: expected a 1/0, true/false, or yes/no flag.")


def quarter_number(value):
    raw = str(value).strip().upper()
    return int(code(raw.removeprefix("Q").strip(), 1, "quarter"))


def reporting_path():
    if REPORTING is not None:
        return REPORTING
    suffix = "_selected_extract" if PROFILE == "selected_extract" else ""
    return HEALTH_FOLDER / "References" / f"Respiratory_{SETTING}{suffix}_Reporting.csv"


def require(frame, fields, label):
    absent = sorted(set(fields) - set(frame.columns))
    if absent:
        raise ValueError(f"{label} missing columns: {', '.join(absent)}")


def table(path, keys, sheet=0):
    if path.suffix.lower() in {".xlsx", ".xlsm"}:
        frame = pd.read_excel(path, sheet_name=sheet, dtype=str)
    else:
        frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig", low_memory=False)
    aliases = {"residence_zip_code": ZIP, "zip_code": ZIP, "zipcode": ZIP,
               "qtr": "quarter", "reporting_year": "year", "reporting_quarter": "quarter"}
    headers = frame.columns.str.strip().str.lower().str.replace(r"[\s-]+", "_", regex=True)
    frame.columns = [aliases.get(name, name) for name in headers]
    if frame.columns.duplicated().any():
        raise ValueError(f"{path.name}: ambiguous column aliases.")
    require(frame, keys, path.name)
    for key in keys:
        if key in {ZIP, COUNTY}:
            frame[key] = frame[key].map(lambda value: code(value, 5, key))
        else:
            values = (frame[key].map(quarter_number) if key == "quarter"
                      else pd.to_numeric(frame[key], errors="raise"))
            if values.isna().any() or not values.mod(1).eq(0).all():
                raise ValueError(f"{path.name}: invalid integer key {key}.")
            if key == "quarter" and not values.between(1, 4).all():
                raise ValueError(f"{path.name}: quarter must be 1–4.")
            frame[key] = values.astype(int)
    if frame.duplicated(keys).any():
        raise ValueError(f"{path.name}: duplicate keys {keys}.")
    if "year" in keys:
        frame = frame.loc[frame.year.between(2013, 2023)].copy()
    return frame


def prepared_path(path, centroid_linked=False):
    force_prepared = centroid_linked and not USE_REVIEWED_PRECOMPUTED_EXPOSURES
    if not force_prepared and path.is_file():
        return path
    folder = RESULTS / "Prepared Respiratory Inputs"
    receipt = folder / "source_preparation_status.csv"
    output = folder / path.name
    if receipt.is_file() and output.is_file():
        statuses = pd.read_csv(receipt).set_index("output").status
        if statuses.get(path.name) == "prepared":
            return output
    bundled_prism = PACKAGED_DATA / PRISM_RELATIVE
    if path == DATA / PRISM_RELATIVE and bundled_prism.is_file():
        return bundled_prism
    return (folder / "unavailable" / path.name) if force_prepared else path


def wind_input_details():
    prepared = RESULTS / "Prepared Respiratory Inputs"
    selected = DAILY_WIND if USE_REVIEWED_PRECOMPUTED_EXPOSURES and DAILY_WIND.is_file() else prepared / WIND_DAY_FILE
    return describe_wind_input(DATA, prepared, selected)


def shoreline_distance_path():
    return RESULTS / "Prepared Respiratory Inputs" / DISTANCES


def bloom_day_path():
    if SHORELINE_BAND_KM is None:
        return prepared_path(DAILY_BLOOM, centroid_linked=True)
    return band_folder(shoreline_distance_path().parent, SHORELINE_BAND_KM) / "Bloom_ZIP_Day.csv"


def restore_missing_shoreline_inputs():
    """Restore a missing shoreline or bloom table with the project installer."""
    if SHORELINE_BAND_KM is None or USE_REVIEWED_PRECOMPUTED_EXPOSURES:
        return
    distances = shoreline_distance_path()
    required = (distances, bloom_day_path())
    missing = [path for path in required if not path.is_file()]
    if not missing:
        return

    from Install_Prepared_Respiratory_Inputs_Spyder import install_inputs

    print("Restoring the bundled prepared inputs:", flush=True)
    for path in missing:
        print(f"  {path}", flush=True)
    install_inputs(DATA, distances.parent)
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"The installer did not restore {path}.")


def restrict_cohort_to_shoreline(cohort, out):
    if SHORELINE_BAND_KM is None:
        return cohort
    if USE_REVIEWED_PRECOMPUTED_EXPOSURES:
        raise ValueError("Disable USE_REVIEWED_PRECOMPUTED_EXPOSURES with a shoreline band.")
    path = shoreline_distance_path()
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run Install_Prepared_Respiratory_Inputs_Spyder.py.")
    distances = table(path, [ZIP])
    require(distances, [COAST_DISTANCE], path.name)
    review = cohort.merge(distances[[ZIP, COAST_DISTANCE]], on=ZIP, how="left", validate="one_to_one")
    numeric(review, [COAST_DISTANCE])
    review["shoreline_band_km"] = SHORELINE_BAND_KM
    review["inside_shoreline_band"] = review[COAST_DISTANCE].between(0, SHORELINE_BAND_KM)
    review.to_csv(out / "shoreline_cohort_audit.csv", index=False)
    if review[COAST_DISTANCE].isna().any() or review[COAST_DISTANCE].lt(0).any():
        raise ValueError("Every approved ZIP needs a valid shoreline distance. Review shoreline_cohort_audit.csv.")
    selected = review.loc[review.inside_shoreline_band, cohort.columns]
    if selected.empty:
        raise ValueError("No approved ZIP centroids are inside the selected shoreline band.")
    return selected


def denominator_path(required=True):
    return find_denominators(DENOMINATORS, DATA, HEALTH_FOLDER, required)


def clinical_codes_path(required=True):
    reference = HEALTH_FOLDER / "References" / "Respiratory_Principal_Code_List.csv"
    if CLINICAL_CODES != reference:
        return find_input(CLINICAL_CODES, required=required)
    approved_csv = find_input(reference, required=False)
    if approved_csv.is_file():
        return approved_csv
    return find_disease_code_workbook(DISEASE_WORKBOOK, DATA, HEALTH_FOLDER, required)


def clinical_codes_table(path=None):
    if path is None:
        path = clinical_codes_path()
    if path.suffix.lower() in {".xlsx", ".xlsm"}:
        if not CLINICAL_WORKBOOK_APPROVED:
            raise ValueError(f"Confirm the principal-diagnosis code list in {path.name} "
                             "before setting CLINICAL_WORKBOOK_APPROVED = True.")
        data = pd.read_excel(path, sheet_name=f"Respiratory_{SETTING}", dtype=str)
        return data.rename(columns={"ICD version": "icd_system", "ICD code": "code"})
    return pd.read_csv(path, dtype=str)


def workbook_path(required=True):
    return find_health_workbook(WORKBOOK, required)


def sheets(book, inspect_only=False):
    chosen = [ws for ws in book.worksheets if re.fullmatch(SHEET_PATTERN, ws.title, re.I)]
    if not chosen and inspect_only:
        chosen = book.worksheets
    if not chosen:
        raise ValueError(f"No data sheets matched SHEET_PATTERN. Available: {book.sheetnames}")
    for ws in chosen:
        ws.reset_dimensions()  # The source extractor uses write-only XLSX sheets.
        rows = ws.iter_rows(values_only=True)
        header = next(rows, None)
        rows.close()
        if header is None:
            raise ValueError(f"{ws.title}: empty sheet.")
        yield ws, [str(x).strip() if x is not None else "" for x in header]


def inspection(out):
    from openpyxl import load_workbook

    if uses_aggregate_health():
        paths = [find_input(ALL_PATIENT_COUNTS, required=False),
                 selected_count_path(SELECTED_RECORD_COUNTS, required=False),
                 find_input(QUARTERLY_EXTRACTION_REPORT, required=False)]
        if REPORTING is not None or reporting_path().is_file():
            paths.append(reporting_path())
    else:
        paths = [workbook_path(required=False), reporting_path(), clinical_codes_path(required=False)]
    paths.extend([find_study_zips(STUDY_ZIPS, required=False),
                  find_cohort(COHORT, STUDY_ZIPS, DATA, required=False), denominator_path(required=False),
                  COMBINED_ENV, EXPOSURE, bloom_day_path(), prepared_path(PRISM)])
    paths.extend(prepared_path(path, centroid_linked=path.name in {"Ozone_ZIP_Quarter.csv",
                 "PM25_ZIP_Quarter.csv"}) for path, _, _ in OPTIONAL)
    if SHORELINE_BAND_KM is not None:
        paths.append(shoreline_distance_path())
    paths = list(dict.fromkeys(paths))
    rows = [dict(path=str(path), exists=path.is_file()) for path in paths]
    wind = wind_input_details()
    rows.append(dict(source="daily onshore wind", path=wind["path"], exists=Path(wind["path"]).is_file(),
                     status=wind["status"], detail=wind["detail"]))
    rows.extend(geography_inventory(DATA / ZIP_GEOGRAPHY_FOLDER))
    pd.DataFrame(rows).to_csv(out / "input_paths.csv", index=False)
    print("Path audit:", out / "input_paths.csv")
    if uses_aggregate_health():
        aggregate_health(out)
        return
    source = workbook_path()
    with source.open("rb") as stream:
        book = load_workbook(stream, read_only=True, data_only=True)
        try:
            headers = {ws.title: header for ws, header in sheets(book, inspect_only=True)}
        finally:
            book.close()
    expected = ["SYS_RECID", "YEAR", "QTR", "ZIPCODE", "TYPE_SERV", "PRINDIAG",
                "REASON_CDE", "ADMITDIAG", "RT_ICD_VERSION", "RT_MAIN_DIAG_FIELD",
                "RT_REDTIDE_Respiratory_MAIN"]
    metadata = {"source": str(source), "sheets": headers, "profile": PROFILE,
                "native_health_headers": {sheet: [item for item in expected if item in header]
                                          for sheet, header in headers.items()},
                "aggregation_sheet_pattern": SHEET_PATTERN}
    (out / "workbook_headers.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Workbook:", source)
    print("Data sheets:", ", ".join(headers))
    print("First-sheet columns:", ", ".join(next(iter(headers.values()))))
    if PROFILE == "principal" and not PRINCIPAL_COVERAGE_CONFIRMED:
        print("Principal-diagnosis capture is pending confirmation. See START_HERE.txt.")


def index(header, field, explicit=None, required=True):
    names = [re.sub(r"[^A-Z0-9]", "", x.upper()) for x in header]
    accepted = (explicit,) if explicit else ALIASES[field]
    choices = {re.sub(r"[^A-Z0-9]", "", x.upper()) for x in accepted}
    hits = [i for i, x in enumerate(names) if x in choices]
    if len(hits) > 1 or (required and not hits):
        raise ValueError(f"Expected one column for {field}. Found {[header[i] for i in hits]}.")
    return hits[0] if hits else None


def icd_code(x):
    raw = str(x).strip().upper()
    return raw.replace(".", "") if re.fullmatch(r"[A-Z0-9]+(?:\.[A-Z0-9]+)?", raw) else ""


def icd_system(x):
    value = re.sub(r"[^A-Z0-9]", "", str(x).strip().upper())
    if value in {"9", "09", "ICD9", "ICD9CM"}:
        return 9
    if value in {"10", "ICD10", "ICD10CM"}:
        return 10
    raise ValueError("Unknown ICD system. Use ICD-9-CM or ICD-10-CM.")


def study_cohort():
    return load_study_cohort(COHORT, STUDY_ZIPS, DATA, EXPECTED_ZIPS, STUDY_COUNTIES)


def reporting_table():
    path = reporting_path()
    reporting = table(path, KEY)
    require(reporting, ["reporting_complete"], path.name)
    reporting["reporting_complete"] = reporting.reporting_complete.map(
        lambda value: flag(value, "reporting_complete") if pd.notna(value) else pd.NA)
    if not reporting.reporting_complete.eq(True).any():
        raise ValueError(f"{path.name}: no ZIP-quarter has verified complete reporting.")
    return reporting[[*KEY, "reporting_complete"]]


def uses_aggregate_health():
    return PROFILE == "selected_extract" and USE_SELECTED_ZIP_QUARTER_CSV


def aggregate_health(out):
    all_patient = find_input(ALL_PATIENT_COUNTS)
    selected = selected_count_path(SELECTED_RECORD_COUNTS)
    report = find_input(QUARTERLY_EXTRACTION_REPORT, required=False)
    health, quarters = read_aggregate_health(all_patient, selected, report)
    setting = health.loc[health.setting.eq(SETTING)].copy()
    reporting_file = reporting_path()
    documented = REPORTING is not None or reporting_file.is_file()
    if documented:
        setting = setting.merge(reporting_table(), on=KEY, how="left", validate="one_to_one")
        checked = setting.reconciliation_status.eq("match")
        observed_positive = (setting.reconciliation_status.eq("reference_missing")
                             & setting.all_patient_observed
                             & setting[RESPIRATORY].gt(0).fillna(False))
        setting["eligible_source_reporting"] = (
            setting.reporting_complete.eq(True).fillna(False) & (checked | observed_positive)
        )
        health.loc[health.setting.eq(SETTING), "eligible_source_reporting"] = (
            setting.eligible_source_reporting.to_numpy(dtype=bool)
        )
    write_health_source_audits(out, health, quarters, selected)

    coverage = setting[[*KEY, "all_patient_records", "all_patient_observed",
                        "reconciliation_status", "eligible_source_reporting"]]
    counts = setting.loc[setting[RESPIRATORY].notna(), [*KEY, RESPIRATORY]].rename(
        columns={RESPIRATORY: Y}).assign(unresolved_principal_records=0)
    audit = {
        "source": str(selected), "all_patient_source": str(all_patient),
        "quarterly_extraction_report": str(report) if report.is_file() else None,
        "reporting_file": str(reporting_file) if documented else None,
        "reporting_basis": "documented reporting" if documented else "observed source records",
        "count_basis": "selected extraction source records before encounter deduplication",
        "setting": SETTING, "profile": PROFILE,
        "observed_all_patient_zip_quarters": int(setting.all_patient_observed.sum()),
        "eligible_source_zip_quarters_before_other_screens": int(setting.eligible_source_reporting.sum()),
        "setting_quarters": quarters.loc[quarters.setting.eq(SETTING),
                                          "reconciliation_status"].value_counts().to_dict(),
    }
    (out / "health_aggregation.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"{SETTING}: {audit['observed_all_patient_zip_quarters']:,} observed all-patient ZIP-quarters.", flush=True)
    print("Health source audit:", out / "health_source_quarter_audit.csv", flush=True)
    return coverage, counts, audit


def write_health_audit(audit, out):
    (out / "health_aggregation.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    columns = ["sheet", "year", "quarter", "rows_with_valid_zip", "eligible_before_dedup"]
    pd.DataFrame(audit["sheet_coverage"], columns=columns).to_csv(
        out / "health_sheet_coverage.csv", index=False)


def selected_counts(zips, out):
    from openpyxl import load_workbook

    source = workbook_path()
    if PROFILE not in {"principal", "selected_extract"}:
        raise ValueError("PROFILE must be principal or selected_extract.")
    approved = set()
    if PROFILE == "principal":
        if not PRINCIPAL_COVERAGE_CONFIRMED:
            raise ValueError("The manuscript outcome requires verified principal-diagnosis capture. "
                             "Replace WORKBOOK with a complete source-based extract or verify capture "
                             "before enabling PRINCIPAL_COVERAGE_CONFIRMED.")
        codes_path = clinical_codes_path()
        codes = clinical_codes_table(codes_path)
        require(codes, ["icd_system", "code"], codes_path.name)
        approved = {(icd_system(system), icd_code(value)) for system, value in
                    codes[["icd_system", "code"]].itertuples(index=False, name=None)}
        shapes = {9: r"(?:\d{3,5}|V\d{2,4}|E\d{3,4})", 10: r"[A-Z]\d[A-Z0-9]{1,5}"}
        if {system for system, _ in approved} != {9, 10} or any(
            not re.fullmatch(shapes[system], value) for system, value in approved
        ):
            raise ValueError("Provide valid, exact codes for both ICD systems.")
    cache_dir = RESULTS / "Respiratory_aggregate_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    stamp = source.stat()
    inputs = {"algorithm": 4, "file": str(source.resolve()), "bytes": stamp.st_size,
              "mtime": stamp.st_mtime_ns, "profile": PROFILE, "setting": SETTING,
              "columns": [PRINCIPAL_COLUMN, ICD_COLUMN, IN_ACUTE_ELIGIBLE_COLUMN],
              "setting_verified": SETTING_ELIGIBILITY_CONFIRMED,
              "sheet_pattern": SHEET_PATTERN, "zips": sorted(zips), "codes": sorted(approved)}
    token = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:20]
    cache = cache_dir / f"{SETTING}_{PROFILE}_{token}.csv"
    receipt = cache.with_suffix(".json")
    if cache.is_file() and receipt.is_file():
        audit = json.loads(receipt.read_text(encoding="utf-8"))
        write_health_audit(audit, out)
        return pd.read_csv(cache, dtype={ZIP: str})

    audit = Counter()
    parsed = Counter()
    eligible_per_sheet = Counter()
    unresolved = Counter()
    with tempfile.TemporaryDirectory(prefix="resp_dedup_", dir=DEDUP_TEMP_DIR) as work:
        with closing(sqlite3.connect(Path(work) / "encounters.sqlite")) as db:
            db.execute("CREATE TABLE seen (year INT, quarter INT, id TEXT, zip TEXT, "
                       "PRIMARY KEY (year, quarter, id)) WITHOUT ROWID")
            db.execute("CREATE TEMP TABLE batch (year INT, quarter INT, id TEXT, zip TEXT)")
            db.execute("CREATE INDEX batch_encounter ON batch(year,quarter,id)")

            def flush(records):
                if not records:
                    return
                db.executemany("INSERT INTO batch VALUES (?,?,?,?)", records)
                if db.execute("SELECT 1 FROM batch GROUP BY year,quarter,id "
                              "HAVING COUNT(DISTINCT zip)>1 LIMIT 1").fetchone() or db.execute(
                    "SELECT 1 FROM batch b JOIN seen s USING(year,quarter,id) "
                    "WHERE b.zip<>s.zip LIMIT 1"
                ).fetchone():
                    raise ValueError("Encounter identifier has conflicting residence ZIPs.")
                cursor = db.execute("INSERT OR IGNORE INTO seen SELECT * FROM batch")
                audit["duplicate_eligible_records"] += len(records) - cursor.rowcount
                db.execute("DELETE FROM batch")
                db.commit()
                records.clear()

            book = load_workbook(source, read_only=True, data_only=True)
            buffer = []
            try:
                for ws, header in sheets(book):
                    print("Streaming", source.name, ws.title, flush=True)
                    z, y, q, rid = [index(header, f) for f in ("zip", "year", "quarter", "id")]
                    principal = index(header, "principal", PRINCIPAL_COLUMN) if approved else None
                    icd = (index(header, "version", ICD_COLUMN, required=bool(ICD_COLUMN))
                           if approved else None)
                    extract_setting = index(header, "extract_setting", required=False)
                    extract_role = (index(header, "extract_role", required=False)
                                    if PROFILE == "selected_extract" else None)
                    extract_resp = (index(header, "extract_resp", required=False)
                                    if PROFILE == "selected_extract" else None)
                    service = index(header, "service", required=not SETTING_ELIGIBILITY_CONFIRMED) if SETTING == "ED" else None
                    acute = index(header, "acute", IN_ACUTE_ELIGIBLE_COLUMN) if IN_ACUTE_ELIGIBLE_COLUMN and SETTING == "IN" else None
                    if SETTING == "IN" and acute is None and not SETTING_ELIGIBILITY_CONFIRMED:
                        raise ValueError("Set IN_ACUTE_ELIGIBLE_COLUMN or verify acute inpatient eligibility upstream.")
                    positions = [p for p in (z, y, q, rid, principal, icd, service, acute,
                                 extract_setting, extract_role, extract_resp) if p is not None]
                    expected_settings = {"ED"} if SETTING == "ED" else {"IN", "INPATIENT"}
                    expected_role = "REASONCDE" if SETTING == "ED" else "ADMITDIAG"
                    for row in ws.iter_rows(min_row=2, max_col=max(positions) + 1, values_only=True):
                        if all(value is None for value in row):
                            continue
                        audit["source_rows"] += 1
                        zip5 = valid_zip(row[z])
                        if zip5 is None:
                            audit["invalid_zip"] += 1
                            continue
                        year = int(code(row[y], 4, "year"))
                        quarter = quarter_number(row[q])
                        if not 1 <= quarter <= 4:
                            raise ValueError("Invalid workbook reporting quarter.")
                        if 2013 <= year <= 2023:
                            parsed[(ws.title, year, quarter)] += 1
                        if zip5 not in zips or not 2013 <= year <= 2023:
                            audit["outside_cohort_or_period"] += 1
                            continue
                        if (extract_setting is not None and row[extract_setting] is not None
                                and str(row[extract_setting]).strip().upper() not in expected_settings):
                            raise ValueError(f"RT_SETTING disagrees with the selected {SETTING} model.")
                        if service is not None and str(row[service]).strip() not in {"2", "2.0"}:
                            audit["excluded_ed_service"] += 1
                            continue
                        if acute is not None and not flag(row[acute], IN_ACUTE_ELIGIBLE_COLUMN):
                            audit["excluded_in_facility"] += 1
                            continue
                        if extract_role is not None:
                            role = re.sub(r"[^A-Z0-9]", "", str(row[extract_role]).strip().upper())
                            if role != expected_role:
                                raise ValueError("The workbook selection role does not match the "
                                                 f"{SETTING} reason/admitting diagnosis profile.")
                        if extract_resp is not None and not flag(row[extract_resp], "respiratory extract flag"):
                            audit["excluded_nonrespiratory_extract"] += 1
                            continue
                        if principal is not None:
                            period_system = 9 if (year, quarter) < (2015, 4) else 10
                            if icd is not None and row[icd] not in (None, ""):
                                system = icd_system(row[icd])
                                if system != period_system:
                                    audit["explicit_icd_differs_from_quarter"] += 1
                            else:
                                system = period_system
                            value = icd_code(row[principal])
                            if not value or not re.fullmatch(shapes[system], value):
                                audit["unresolved_principal"] += 1
                                unresolved[(zip5, year, quarter)] += 1
                            if (system, value) not in approved:
                                audit["not_in_principal_phenotype"] += 1
                                continue
                        record = str(row[rid]).strip() if row[rid] is not None else ""
                        record = re.sub(r"\.0+$", "", record) if re.fullmatch(r"\d+\.0+", record) else record
                        if not record:
                            raise ValueError("An eligible encounter is missing its record identifier.")
                        eligible_per_sheet[(ws.title, year, quarter)] += 1
                        buffer.append((year, quarter, record, zip5))
                        if len(buffer) >= 25000:
                            flush(buffer)
                flush(buffer)
                counts = pd.read_sql_query("SELECT zip AS residence_zip, year, quarter, COUNT(*) AS encounters "
                                           "FROM seen GROUP BY zip,year,quarter", db)
            finally:
                book.close()
        last = source.stat()
        if (last.st_size, last.st_mtime_ns) != (stamp.st_size, stamp.st_mtime_ns):
            raise RuntimeError("Workbook changed during aggregation. Close it and rerun.")
        audit["unique_eligible_records"] = int(counts[Y].sum())
        coding = pd.DataFrame.from_records(
            ((*key, n) for key, n in unresolved.items()),
            columns=[*KEY, "unresolved_principal_records"])
        counts = counts.merge(coding, on=KEY, how="outer", validate="one_to_one")
        seen_periods = {(year, quarter) for _, year, quarter in parsed}
        aggregate_meta = {"source": str(source), "profile": PROFILE, "counts": dict(audit),
            "missing_sheet_quarters_with_valid_zip": [f"{year}Q{quarter}" for year in range(2013, 2024)
                for quarter in range(1, 5) if (year, quarter) not in seen_periods],
            "sheet_coverage": [{"sheet": sheet, "year": year, "quarter": quarter,
                "rows_with_valid_zip": parsed[(sheet, year, quarter)],
                "eligible_before_dedup": eligible_per_sheet[(sheet, year, quarter)]}
                for sheet, year, quarter in sorted(parsed)]}
        with tempfile.TemporaryDirectory(prefix=".aggregate_stage_", dir=cache_dir) as stage:
            temp = Path(stage)
            counts.to_csv(temp / "counts.csv", index=False)
            (temp / "receipt.json").write_text(json.dumps(aggregate_meta, indent=2), encoding="utf-8")
            (temp / "counts.csv").replace(cache)
            (temp / "receipt.json").replace(receipt)
    write_health_audit(aggregate_meta, out)
    return counts


def join(frame, right, keys, label, joins):
    common = (set(frame) & set(right)) - set(keys)
    if common:
        raise ValueError(f"{label} duplicates columns: {sorted(common)}")
    frame = frame.merge(right, on=keys, how="left", validate="many_to_one", indicator=True)
    joins.append({"source": label, "rows_after_join": len(frame),
                  "matched_rows": int(frame["_merge"].eq("both").sum())})
    return frame.drop(columns="_merge")


def numeric(frame, fields):
    for col in fields:
        values = pd.to_numeric(frame[col], errors="raise").astype(float)
        if np.isinf(values).any():
            raise ValueError(f"{col} contains nonfinite values.")
        frame[col] = values


def daily_input(path):
    frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    require(frame, [ZIP, "date"], path.name)
    frame[ZIP] = frame[ZIP].map(lambda x: code(x, 5, ZIP))
    date = pd.to_datetime(frame.date, format="%Y-%m-%d", errors="raise")
    if date.isna().any() or frame.assign(date=date).duplicated([ZIP, "date"]).any():
        raise ValueError(f"{path.name}: missing or duplicate ZIP-day key.")
    frame["date"] = date
    frame["year"], frame["quarter"] = date.dt.year, date.dt.quarter
    return frame.loc[frame.year.between(2013, 2023)].copy()


def daily_exposure():
    if SHORELINE_BAND_KM is not None:
        validate_shoreline_preparation(DATA, shoreline_distance_path().parent)
    bloom_path = bloom_day_path()
    wind_input = wind_input_details()
    if not bloom_path.is_file():
        raise FileNotFoundError(
            f"Missing {bloom_path}. Run Install_Prepared_Respiratory_Inputs_Spyder.py for the bundled shoreline bands.")
    bloom = daily_input(bloom_path)
    if SHORELINE_BAND_KM is not None:
        require(bloom, ["shoreline_band_km"], bloom_path.name)
        numeric(bloom, ["shoreline_band_km"])
        if not bloom.shoreline_band_km.eq(SHORELINE_BAND_KM).all():
            raise ValueError("The prepared bloom file has an unexpected shoreline band.")
    require(bloom, ["bloom_cells_l"], bloom_path.name)
    numeric(bloom, ["bloom_cells_l"])
    if bloom.bloom_cells_l.lt(0).any():
        raise ValueError("Bloom cells/L must be nonnegative.")
    bloom[BLOOM] = np.log1p(bloom.bloom_cells_l)
    sample = bloom.groupby(KEY, as_index=False).agg(
        bloom_log_cells=(BLOOM, "mean"), bloom_sample_days=(BLOOM, "count"))
    print(f"Onshore wind [{wind_input['status']}]: {wind_input['detail']}", flush=True)
    if not wind_input["usable"]:
        if MODEL == "DLNM":
            return sample
        raise ValueError(f"XGBoost wind input needs preparation. {wind_input['detail']}")
    wind_path = Path(wind_input["path"])
    wind = daily_input(wind_path)
    if "onshore_wind_ms" not in wind:
        vectors = ["u10_ms", "v10_ms", "landward_east", "landward_north"]
        require(wind, vectors, wind_path.name)
        numeric(wind, vectors)
        normal = np.hypot(wind.landward_east, wind.landward_north).dropna()
        if not np.isclose(normal, 1., atol=.02).all():
            raise ValueError("Landward direction must be a unit vector.")
        wind["onshore_wind_ms"] = wind.u10_ms * wind.landward_east + wind.v10_ms * wind.landward_north
        wind["wind_speed_ms"] = np.hypot(wind.u10_ms, wind.v10_ms)
    numeric(wind, ["onshore_wind_ms"])
    daily = bloom.merge(wind[[ZIP, "date", "onshore_wind_ms"]], on=[ZIP, "date"],
                        how="left", validate="one_to_one")
    daily["bloom_onshore"] = daily[BLOOM] * daily.onshore_wind_ms.clip(lower=0)
    pair = daily.groupby(KEY, as_index=False).agg(
        bloom_onshore=("bloom_onshore", "mean"), bloom_paired_days=("bloom_onshore", "count"))
    wind_summary = {"onshore_wind_ms": ("onshore_wind_ms", "mean"),
                    "wind_days": ("onshore_wind_ms", "count")}
    if "wind_speed_ms" in wind:
        numeric(wind, ["wind_speed_ms"])
        wind_summary["wind_speed_ms"] = ("wind_speed_ms", "mean")
    wind_q = wind.groupby(KEY, as_index=False).agg(**wind_summary)
    return sample.merge(pair, on=KEY, validate="one_to_one").merge(
        wind_q, on=KEY, how="outer", validate="one_to_one")


def add_environment(panel, joins):
    if USE_REVIEWED_PRECOMPUTED_EXPOSURES and COMBINED_ENV.is_file():
        env = table(COMBINED_ENV, KEY)
        if COUNTY in env:
            check = env[[ZIP, COUNTY]].merge(panel[[ZIP, COUNTY]].drop_duplicates(), on=ZIP,
                                             suffixes=("_input", "_cohort"))
            if not check[COUNTY + "_input"].map(lambda x: code(x, 5, COUNTY)).eq(
                check[COUNTY + "_cohort"]
            ).all():
                raise ValueError("Environmental panel and verified cohort have different county assignments.")
        panel = join(panel, env[[*KEY, *[c for c in NUMERIC if c in env]]], KEY, COMBINED_ENV.name, joins)
    else:
        precomputed = USE_REVIEWED_PRECOMPUTED_EXPOSURES and EXPOSURE.is_file()
        bloom = table(EXPOSURE, KEY) if precomputed else daily_exposure()
        label = str(EXPOSURE) if precomputed else str(bloom_day_path())
        if not precomputed:
            wind = wind_input_details()
            if wind["usable"]:
                label += " + " + wind["path"]
        panel = join(panel, bloom[[*KEY, *[c for c in NUMERIC if c in bloom and c not in CLIMATE]]],
                     KEY, label, joins)
        prism_path = prepared_path(PRISM)
        prism = table(prism_path, [COUNTY, *TIME])
        require(prism, CLIMATE, prism_path.name)
        panel = join(panel, prism[[COUNTY, *TIME, *CLIMATE]], [COUNTY, *TIME], str(prism_path), joins)
    for configured, keys, fields in OPTIONAL:
        zip_air = configured.name in {"Ozone_ZIP_Quarter.csv", "PM25_ZIP_Quarter.csv"}
        path = prepared_path(configured, centroid_linked=zip_air)
        use = [f for f in fields if f not in panel]
        if path.is_file() and use:
            right = table(path, keys)
            if zip_air and COUNTY in right:
                check = right[[ZIP, COUNTY]].drop_duplicates().merge(
                    panel[[ZIP, COUNTY]].drop_duplicates(), on=ZIP, suffixes=("_input", "_cohort"))
                if not check[f"{COUNTY}_input"].map(lambda x: code(x, 5, COUNTY)).eq(
                        check[f"{COUNTY}_cohort"]).all():
                    raise ValueError(f"{path.name} has stale cohort county assignments. Rebuild it.")
            use = [f for f in use if f in right]
            if use:
                panel = join(panel, right[[*keys, *use]], keys, str(path), joins)
    required = [BLOOM, "bloom_sample_days", *CLIMATE] if MODEL == "DLNM" else [
        BLOOM, "bloom_onshore", "onshore_wind_ms", "bloom_paired_days", *CLIMATE]
    require(panel, required, "Environmental inputs")
    numeric(panel, [c for c in NUMERIC if c in panel])
    for col in (BLOOM, "bloom_onshore", "precip_mm", "wind_speed_ms"):
        if col in panel and panel[col].lt(0).any():
            raise ValueError(f"{col} must be nonnegative.")
    periods = pd.PeriodIndex.from_fields(year=panel.year, quarter=panel.quarter, freq="Q")
    days = (periods.end_time.normalize() - periods.start_time).days + 1
    for col in ("bloom_sample_days", "bloom_paired_days", "wind_days", "ozone_days", "pm25_days"):
        if col in panel and (panel[col].lt(0) | panel[col].gt(days) | panel[col].fillna(0).mod(1).ne(0)).any():
            raise ValueError(f"Invalid quarterly day count in {col}.")
    if {"bloom_paired_days", "bloom_sample_days"}.issubset(panel):
        if panel.bloom_paired_days.gt(panel.bloom_sample_days).any():
            raise ValueError("Paired bloom–wind days exceed sampled bloom days.")
    return panel


def panel_for_model(out):
    aggregate = uses_aggregate_health()
    if aggregate:
        coverage, counts, health_audit = aggregate_health(out)
        coverage_basis = health_audit["reporting_file"] or health_audit["all_patient_source"]
        outcomes_source = health_audit["source"]
        coverage_field = "eligible_source_reporting"
    cohort = restrict_cohort_to_shoreline(study_cohort(), out)
    if not aggregate:
        coverage = reporting_table()
        coverage_basis = reporting_path().name
        coverage_field = "reporting_complete"
    bounds = pd.MultiIndex.from_product([range(2013, 2024), range(1, 5)], names=TIME).to_frame(index=False)
    panel = cohort.merge(bounds, how="cross")
    joins = []
    source = denominator_path()
    den = table(source, KEY, DENOMINATOR_SHEET)
    require(den, [POP, SCREEN], source.name)
    numeric(den, [POP])
    review_fields = [field for field in ("acs_5yr_population", "zcta_boundary_vintage",
        "study_map_county_fips", "census_zcta_overlap_county_fips", "population_moe90_percent",
        "boundary_transition_change_at_least_20_percent_flag") if field in den]
    review = panel[[*KEY, COUNTY]].merge(
        den[[*KEY, POP, SCREEN, *review_fields]], on=KEY, how="left", validate="one_to_one")
    review["denominator_usable"] = review[SCREEN].map(lambda value: flag(value, SCREEN)) & review[POP].gt(0)
    overlap_col = "census_zcta_overlap_county_fips"
    if overlap_col in review:
        review["county_overlaps_zcta"] = [county in re.findall(r"\b\d{5}\b", str(overlap))
            if pd.notna(overlap) else pd.NA for county, overlap in zip(review[COUNTY], review[overlap_col])]
        mismatch = review.denominator_usable & review.county_overlaps_zcta.eq(False)
        review.to_csv(out / "denominator_cohort_review.csv", index=False)
        if mismatch.any():
            raise ValueError("The approved cohort county has no land overlap with the same-code ZCTA "
                             "in some usable ZIP-quarters. Review denominator_cohort_review.csv.")
    else:
        review.to_csv(out / "denominator_cohort_review.csv", index=False)
    den = review.loc[review.denominator_usable, [*KEY, POP]]
    panel = join(panel, den, KEY, str(source), joins)
    panel = add_environment(panel, joins)
    panel = join(panel, coverage, KEY, coverage_basis, joins)
    pd.DataFrame(joins).to_csv(out / "source_join_audit.csv", index=False)
    if not aggregate:
        counts = selected_counts(set(cohort[ZIP]), out)
        outcomes_source = workbook_path().name
    panel = join(panel, counts, KEY, outcomes_source, joins)
    pd.DataFrame(joins).to_csv(out / "source_join_audit.csv", index=False)
    observed = panel[coverage_field].eq(True).fillna(False)
    panel["observed_reporting"] = observed
    panel["unresolved_principal_records"] = panel.unresolved_principal_records.fillna(0)
    # If no known case exists and an unresolved principal code could be a case, leave the count unknown.
    unresolved_only = observed & panel[Y].isna() & panel.unresolved_principal_records.gt(0)
    panel.loc[observed & panel[Y].isna() & ~unresolved_only, Y] = 0
    panel.loc[~observed, Y] = np.nan
    panel = panel.sort_values(KEY).reset_index(drop=True)
    panel["time"] = (panel.year - 2013) * 4 + panel.quarter - 1
    panel["pandemic"] = panel.year.between(2020, 2021).astype(int)
    valid_bloom = panel[BLOOM].notna()
    if "bloom_sample_days" in panel:
        valid_bloom &= panel.bloom_sample_days.ge(MIN_BLOOM_DAYS)
    panel["lag0"] = panel[BLOOM].where(valid_bloom)
    panel["lag1"] = panel.groupby(ZIP, sort=False).lag0.shift()
    valid_lags = panel[["lag0", "lag1"]].notna().all(axis=1)
    outcome_period = panel.year.between(START_OUTCOME_YEAR, END_OUTCOME_YEAR)
    if MODEL == "DLNM":
        exposure_ok = valid_lags
        require(panel, DLNM_EXTRA_ADJUSTERS, "DLNM adjustment variables")
        environment_ok = panel[CLIMATE + DLNM_EXTRA_ADJUSTERS].notna().all(axis=1)
        if EXCLUDE_PANDEMIC:
            outcome_period &= panel.pandemic.eq(0)
    else:
        exposure_ok = valid_bloom & panel.bloom_paired_days.ge(MIN_BLOOM_DAYS)
        exposure_ok &= panel[["bloom_onshore", "onshore_wind_ms"]].notna().all(axis=1)
        environment_ok = pd.Series(True, index=panel.index)
    eligible = panel[Y].notna() & panel[POP].notna() & exposure_ok & environment_ok & outcome_period
    audits = {"grid_rows": 1, "reporting_ok": panel.observed_reporting,
              "denominators_ok": panel[POP].notna(), "exposure_ok": exposure_ok,
              "covariates_ok": environment_ok, "outcome_period": outcome_period,
              "observed_zero": panel[Y].eq(0), "unknown_count": panel[Y].isna(),
              "unresolved_principal_records": panel.unresolved_principal_records, "eligible": eligible}
    if aggregate:
        audits["all_patient_observed"] = panel.all_patient_observed.eq(True).fillna(False)
        audits["reconciled_source_quarter"] = panel.reconciliation_status.eq("match")
    (panel.assign(**audits).groupby(TIME)[list(audits)].sum()
     .to_csv(out / "quarter_coverage.csv"))
    available = [c for c in NUMERIC if c in panel]
    panel.groupby("year")[available].count().to_csv(out / "covariate_nonmissing_by_year.csv")
    # Preserve the outcome-independent reference population before filtering by case availability.
    references = panel.loc[valid_lags & panel[POP].notna() & outcome_period, ["lag0", "lag1"]].to_numpy().ravel()
    return panel.loc[eligible].copy(), references


def log_time(frame):
    return np.log(frame[POP].to_numpy(dtype=float) / 1000.0)


def main():
    if ACTION not in {"inspect", "audit", "run"}:
        raise ValueError("ACTION must be inspect, audit, or run.")
    if SHORELINE_BAND_KM is not None and SHORELINE_BAND_KM not in BANDS_KM:
        raise ValueError(f"Set SHORELINE_BAND_KM to one of {BANDS_KM}.")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    band = f"shore{int(SHORELINE_BAND_KM):02d}km" if SHORELINE_BAND_KM is not None else "centroid"
    out = RESULTS / f"Respiratory_{SETTING}_{MODEL}" / f"{ACTION}_{PROFILE}_{band}_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    print("Outputs:", out, flush=True)
    if ACTION == "inspect":
        inspection(out)
        return
    if THREADS < 1 or MIN_BLOOM_DAYS < 1:
        raise ValueError("THREADS and MIN_BLOOM_DAYS must be positive.")
    if not 2013 <= START_OUTCOME_YEAR <= END_OUTCOME_YEAR <= 2023:
        raise ValueError("Set outcome years within 2013–2023.")
    if len(set(DLNM_EXTRA_ADJUSTERS)) != len(DLNM_EXTRA_ADJUSTERS) or not set(DLNM_EXTRA_ADJUSTERS).issubset(
        {"ozone_ppb", "pm25_ug_m3", "influenza_pct", "rsv_pct"}
    ):
        raise ValueError("DLNM_EXTRA_ADJUSTERS must contain distinct optional sensitivity predictors.")
    restore_missing_shoreline_inputs()
    frame, reference = panel_for_model(out)
    if uses_aggregate_health():
        health = json.loads((out / "health_aggregation.json").read_text(encoding="utf-8"))
    else:
        health = {"source": str(workbook_path()), "reporting_file": str(reporting_path()),
                  "reporting_basis": "documented reporting", "count_basis": "workbook aggregation"}
    (out / "run_settings.json").write_text(json.dumps(
        {"model": MODEL, "setting": SETTING, "profile": PROFILE, "denominator_screen": SCREEN,
         "reporting": health["reporting_file"], "reporting_basis": health["reporting_basis"],
         "count_basis": health["count_basis"], "min_bloom_days": MIN_BLOOM_DAYS,
         "shoreline_band_km": SHORELINE_BAND_KM,
         "starting_residence_zips": EXPECTED_ZIPS,
         "source_cohort": str(find_cohort(COHORT, STUDY_ZIPS, DATA)),
         "zip_geography_folder": str(DATA / ZIP_GEOGRAPHY_FOLDER),
         "prepared_wind_input": wind_input_details(),
         "outcome_years": [START_OUTCOME_YEAR, END_OUTCOME_YEAR],
         "exclude_pandemic_dlnm": EXCLUDE_PANDEMIC if MODEL == "DLNM" else None,
         "dlnm_additional_adjusters": DLNM_EXTRA_ADJUSTERS if MODEL == "DLNM" else [],
         "eligible_rows": len(frame),
         "eligible_zips": frame[ZIP].nunique(), "eligible_counties": frame[COUNTY].nunique(),
         "source": health["source"], "all_patient_counts": health.get("all_patient_source"),
         "prediction_scope": "retrospective" if MODEL == "XGBoost" else None},
        indent=2), encoding="utf-8")
    if ACTION == "audit":
        print(f"Audit complete. {len(frame):,} ZIP-quarters eligible. See", out / "quarter_coverage.csv", flush=True)
        return
    if len(frame) < 50 or frame[Y].sum() == 0:
        raise ValueError("Insufficient eligible observations or events. See quarter_coverage.csv.")
    fit_models(frame, reference, out)
    print("Finished:", out, flush=True)



def spline(values, name):
    from patsy import build_design_matrices, dmatrix

    vals = np.asarray(values, dtype=float)
    if np.unique(vals).size < 5:
        raise ValueError(f"Insufficient unique {name} values for a 3-df natural cubic spline.")
    basis = dmatrix("cr(x, df=3, constraints='center') - 1", {"x": vals})

    def evaluate(x):
        return np.asarray(build_design_matrices([basis.design_info], {"x": np.asarray(x)})[0])

    return evaluate


def columns(prefix, matrix, rows):
    return pd.DataFrame(matrix, index=rows, columns=[prefix + str(i + 1) for i in range(matrix.shape[1])])


def design(frame, basis, kind, wind=False):
    x = pd.DataFrame({"intercept": 1.0, "temp_c": frame.temp_c,
                      "precip_100mm": frame.precip_mm / 100.0}, index=frame.index)
    if frame.pandemic.nunique() > 1:
        x["pandemic"] = frame.pandemic
    for col in DLNM_EXTRA_ADJUSTERS:
        x[col] = frame[col]
    effects = pd.get_dummies(frame[[ZIP, "quarter"]].astype(str), drop_first=True, dtype=float)
    time = columns("time_", spline(frame.time, "time")(frame.time), frame.index)
    x = pd.concat([x, effects, time], axis=1)
    if kind == "linear":
        x["lag0_linear"] = frame.lag0
        x["lag1_linear"] = frame.lag1
    else:
        x = pd.concat([x, columns("lag0_", basis(frame.lag0), frame.index)], axis=1)
        if kind != "same_q":
            x = pd.concat([x, columns("lag1_", basis(frame.lag1), frame.index)], axis=1)
    if wind:
        centered = frame.onshore_wind_ms - frame.onshore_wind_ms.median()
        x["wind_centered"] = centered
        for col in (c for c in x if c.startswith("lag0_")):
            x["wind_x_" + col] = x[col] * centered
    return x


def fit_model(frame, x, poisson_only):
    import statsmodels.api as sm

    y = frame[Y]
    off = log_time(frame)
    if len(frame) <= x.shape[1] + 5 or np.linalg.matrix_rank(x.to_numpy()) != x.shape[1]:
        raise ValueError("The lag and adjustment design is rank deficient or has too few observations.")
    groups = frame[COUNTY].nunique()
    if groups < 5:
        raise ValueError("At least five observed counties are required for approximate county-clustered inference.")
    poisson = sm.GLM(y, x, family=sm.families.Poisson(), offset=off)
    cov = {"cov_type": "cluster", "cov_kwds": {"groups": frame[COUNTY].to_numpy()}}
    if poisson_only:
        fitted = poisson.fit(maxiter=200, **cov)
        alpha = np.nan
    else:
        initial = poisson.fit(maxiter=200)
        if not initial.converged or not np.isfinite(initial.fittedvalues).all():
            raise ValueError("Poisson initialization did not converge.")
        mu = initial.fittedvalues.to_numpy()
        alpha = max(1e-6, float(np.sum((y.to_numpy() - mu) ** 2 - mu) / np.sum(mu ** 2)))
        fitted = sm.GLM(y, x, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit(
            maxiter=200, **cov)
    if not fitted.converged or not np.isfinite(fitted.params).all():
        raise ValueError("Count-model fitting failed to converge.")
    return fitted, alpha


def rr_curve(fitted, frame, basis, kind, grid, reference, wind=None):
    from scipy.stats import t

    names = list(fitted.params.index)
    delta = (np.asarray(grid) - reference)[:, None] if kind == "linear" else (
        basis(grid) - basis([reference]))
    quantile = t.ppf(0.975, frame[COUNTY].nunique() - 1)
    covariance = fitted.cov_params().to_numpy()
    outputs = []
    lag_terms = ("lag0",) if kind == "same_q" or wind is not None else ("lag0", "lag1", "joint")
    for term in lag_terms:
        weights = np.zeros((len(grid), len(names)))
        targets = ("lag0", "lag1") if term == "joint" else (term,)
        for lag in targets:
            labels = [lag + "_linear"] if kind == "linear" else [lag + "_" + str(i + 1)
                                                                  for i in range(delta.shape[1])]
            weights[:, [names.index(n) for n in labels]] = delta
            if wind is not None:
                weights[:, [names.index("wind_x_" + n) for n in labels]] = (
                    delta * (wind - frame.onshore_wind_ms.median()))
        eta = weights @ fitted.params.to_numpy()
        variance = np.einsum("ij,jk,ik->i", weights, covariance, weights)
        if not np.isfinite(variance).all() or (variance < -1e-9).any():
            raise ValueError("The clustered covariance is not valid for these contrasts.")
        err = quantile * np.sqrt(np.maximum(variance, 0))
        with np.errstate(over="ignore", under="ignore"):
            estimates = [np.exp(v) for v in (eta, eta - err, eta + err)]
        outputs.append(pd.DataFrame({"contrast": term, "bloom_log": grid, "reference_log": reference,
                                     "rr": estimates[0], "ci95_low": estimates[1], "ci95_high": estimates[2],
                                     "onshore_wind_ms": np.nan if wind is None else wind}))
    return pd.concat(outputs, ignore_index=True)


def choose_concentrations(reference, frame):
    lower = max(frame.lag0.min(), frame.lag1.min())
    upper = min(frame.lag0.max(), frame.lag1.max())
    if lower >= upper:
        raise ValueError("The two lags have no common exposure range.")
    available = reference[(reference >= lower) & (reference <= upper)]
    if len(available) < 10:
        raise ValueError("Too few outcome-independent concentrations within common support.")
    ref, hi = np.quantile(available, [.25, .75])
    if hi <= ref:
        positive = available[available > ref]
        if not len(positive):
            raise ValueError("The reference and higher concentrations cannot be distinguished.")
        hi = np.median(positive)
    low_grid, high_grid = np.quantile(available, [.10, .90])
    grid = np.unique(np.r_[np.linspace(min(ref, low_grid), max(hi, high_grid), 81), ref, hi])
    return float(ref), float(hi), grid


def fit_models(frame, reference_pool, out):
    from threadpoolctl import threadpool_limits

    has_events = frame.groupby(ZIP)[Y].transform("sum").gt(0)
    dropped = frame.loc[~has_events]
    pd.DataFrame([{"all_zero_zip_rows": len(dropped), "all_zero_zips": dropped[ZIP].nunique()}]).to_csv(
        out / "dlnm_zero_event_zip_audit.csv", index=False)
    frame = frame.loc[has_events].copy()
    # Keep the two lag spline bases identical before assigning separate lag coefficients.
    basis = spline(frame[["lag0", "lag1"]].to_numpy().ravel(), "bloom")
    ref, high, grid = choose_concentrations(reference_pool, frame)
    support = frame[["lag0", "lag1"]].describe(percentiles=[.1, .25, .5, .75, .9])
    support.to_csv(out / "lag_exposure_support.csv")
    frame[["lag0", "lag1"]].corr().to_csv(out / "lag_correlation.csv")
    support_counts = {
        "reference_log": ref, "higher_log": high,
        "both_at_or_below_reference": int((frame.lag0.le(ref) & frame.lag1.le(ref)).sum()),
        "both_at_or_above_higher": int((frame.lag0.ge(high) & frame.lag1.ge(high)).sum()),
    }
    pd.DataFrame([support_counts]).to_csv(out / "joint_lag_support.csv", index=False)
    specs = [
        ("negative_binomial_dlnm", "dlnm", False),
        ("same_quarter_spline", "same_q", False),
        ("two_lag_linear", "linear", False),
        ("poisson_quasi_likelihood_dlnm", "dlnm", True),
    ]
    rows = []
    curves = []
    with threadpool_limits(limits=THREADS, user_api="blas"):
        for label, kind, is_poisson in specs:
            print("Fitting", label, flush=True)
            try:
                x = design(frame, basis, kind)
                fit, alpha = fit_model(frame, x, is_poisson)
                result = rr_curve(fit, frame, basis, kind, grid, ref).assign(model=label)
                curves.append(result)
                rows.append({"model": label, "status": "ok", "n": len(frame), "nb2_alpha": alpha,
                             "pearson_per_df": fit.pearson_chi2 / fit.df_resid})
                if label == "negative_binomial_dlnm":
                    resid = frame[[ZIP, COUNTY, "year", "quarter", "time"]].copy()
                    resid["pearson"] = fit.resid_pearson
                    prev = resid[[ZIP, "time", "pearson"]].assign(time=lambda data: data.time + 1)
                    adjacent = resid.merge(prev, on=[ZIP, "time"], suffixes=("", "_previous"))
                    (resid.groupby([COUNTY, "year"]).pearson.agg(["size", "mean"])
                     .to_csv(out / "county_year_residuals.csv"))
                    (adjacent[["pearson", "pearson_previous"]].corr()
                     .to_csv(out / "adjacent_quarter_residual_correlation.csv"))
            except (ValueError, np.linalg.LinAlgError) as exc:
                rows.append({"model": label, "status": str(exc), "n": len(frame)})
        if WIND_SENSITIVITY and "onshore_wind_ms" in frame:
            label = "wind_modifier_lag0"
            sub = frame.dropna(subset=["onshore_wind_ms"]).copy()
            try:
                if len(sub) < 50 or sub.onshore_wind_ms.nunique() < 5:
                    raise ValueError("Too few rows with varying onshore wind.")
                low, high_wind = sub.onshore_wind_ms.quantile([.25, .75])
                if low >= high_wind:
                    raise ValueError("The wind quartiles coincide.")
                support_low = sub.loc[sub.onshore_wind_ms.le(sub.onshore_wind_ms.median()), "lag0"]
                support_high = sub.loc[sub.onshore_wind_ms.gt(sub.onshore_wind_ms.median()), "lag0"]
                common = grid[(grid >= max(support_low.min(), support_high.min()))
                              & (grid <= min(support_low.max(), support_high.max()))]
                if not np.isin(ref, common) or len(common) < 2:
                    raise ValueError("Insufficient common bloom support across wind strata.")
                fit, alpha = fit_model(sub, design(sub, basis, "dlnm", wind=True), False)
                for level in (low, high_wind):
                    curves.append(rr_curve(fit, sub, basis, "dlnm", common, ref, wind=level).assign(model=label))
                rows.append({"model": label, "status": "ok", "n": len(sub), "nb2_alpha": alpha})
            except (ValueError, np.linalg.LinAlgError) as exc:
                rows.append({"model": label, "status": str(exc), "n": len(sub)})
    pd.DataFrame(rows).to_csv(out / "model_fit_status.csv", index=False)
    if curves:
        results = pd.concat(curves, ignore_index=True)
        results.to_csv(out / "rate_ratio_curves.csv", index=False)
        results.loc[results.bloom_log.eq(high)].to_csv(out / "rate_ratio_contrasts.csv", index=False)
    if rows[0]["status"] != "ok":
        raise RuntimeError("Primary DLNM failed. See model_fit_status.csv.")


if __name__ == "__main__":
    main()
