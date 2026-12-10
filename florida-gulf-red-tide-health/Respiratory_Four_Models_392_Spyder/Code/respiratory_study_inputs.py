"""Resolve and validate study inputs shared by the respiratory analysis scripts."""

from pathlib import Path

import pandas as pd

from respiratory_file_paths import ZIP_GEOGRAPHY_FILES, ZIP_GEOGRAPHY_FOLDER, find_input

RESPIRATORY_WORKBOOKS = {"ED": "Respiratory_ED.xlsx", "IN": "Respiratory_IN.xlsx"}
DISEASE_CODE_WORKBOOK = "Red Tide Related Diseases.xlsx"
MAP_ONLY_ZIPS = {"00041", "00043", "00097", "00098"}
STUDY_SOURCE_ZIP_COUNT = 392
STUDY_COHORT_FILENAME = f"Study_Cohort_{STUDY_SOURCE_ZIP_COUNT}.csv"
STUDY_COHORT_DIRECTORY = Path("County") / "StudyCounties"
PRISM_RELATIVE = Path("Pecipitation and Temp") / "PRISM_County_Quarter.csv"
PACKAGED_DATA = Path(__file__).resolve().parents[1] / "Prepared_Data"


def find_health_workbook(path, required=True):
    """Resolve the named Excel workbook used for both inspection and modeling."""
    if path.is_file():
        return path
    alternate_suffix = ".xlsx" if path.suffix.lower() == ".xlsm" else ".xlsm"
    alternate = path.with_suffix(alternate_suffix)
    if alternate.is_file():
        return alternate
    return find_input(path, (alternate,), required)


def find_cohort(approved, study_zips, data_root, required=True):
    legacy = data_root / "Zip Code" / approved.name
    bundled = PACKAGED_DATA / STUDY_COHORT_DIRECTORY / approved.name
    source = find_study_zips(study_zips, required=False)
    return find_input(approved, (legacy, bundled, source), required)


def find_study_zips(path, required=True):
    return find_input(path, (path.with_name("StudyZips_TableToExcel.xlsx"),), required)


def find_disease_code_workbook(path, data_root, health_folder, required=True):
    locations = tuple(folder / path.name for folder in
                      (data_root, health_folder, health_folder / "References"))
    return find_input(path, locations, required)


def find_denominators(path, data_root, health_folder, required=True):
    alternatives = [
        folder / path.name for folder in (data_root / "Demographic Data",
                                           health_folder / "References", health_folder, data_root)
    ]
    return find_input(path, alternatives, required)


def geography_code(column, label):
    codes = column.astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)
    if not codes.str.fullmatch(r"\d{1,5}").fillna(False).all():
        raise ValueError(f"Use numeric five-digit codes in {label}.")
    return codes.str.zfill(5)


def read_zip_source(path, exclude_map_only=False):
    if path.suffix.lower() in {".xlsx", ".xlsm"}:
        zips = pd.read_excel(path, dtype=str)
    else:
        zips = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    aliases = {"zip_code": "residence_zip", "zipcode": "residence_zip",
               "residence_zip_code": "residence_zip"}
    labels = zips.columns.str.strip().str.lower().str.replace(r"[\s-]+", "_", regex=True)
    zips.columns = [aliases.get(label, label) for label in labels]
    if zips.columns.duplicated().any() or "residence_zip" not in zips:
        raise ValueError(f"{path.name} needs one unambiguous residence ZIP column.")
    zips["residence_zip"] = geography_code(zips["residence_zip"], "residence ZIP")
    if exclude_map_only:
        zips = zips.loc[~zips["residence_zip"].isin(MAP_ONLY_ZIPS)].copy()
    if zips["residence_zip"].str.startswith("00").any() or zips["residence_zip"].duplicated().any():
        raise ValueError(f"{path.name} contains map-only or duplicate ZIP codes.")
    return zips


def read_approved_cohort(path, expected_zips, study_counties):
    cohort = read_zip_source(path)
    if len(cohort) != expected_zips or "county_fips" not in cohort:
        county_detail = " and no county_fips column" if "county_fips" not in cohort else ""
        raise ValueError(f"{path.name} has {len(cohort)} unique ZIPs{county_detail}. "
                         f"Supply the reviewed {expected_zips}-ZIP list with residence_zip and "
                         f"county_fips in Study_Cohort_{expected_zips}.csv beside StudyZips.csv.")
    cohort["county_fips"] = geography_code(cohort["county_fips"], "county FIPS")
    if set(cohort["county_fips"]) != set(study_counties):
        raise ValueError(f"{path.name} has {cohort['county_fips'].nunique()} county codes. "
                         f"Expected the {len(study_counties)} study counties.")
    fields = ["residence_zip", "county_fips"]
    if "coastal_zone" in cohort:
        fields.append("coastal_zone")
    return cohort[fields]


def load_study_cohort(approved, study_zips, data_root, expected_zips, study_counties):
    path = find_cohort(approved, study_zips, data_root)
    cohort = read_approved_cohort(path, expected_zips, study_counties)
    source = find_study_zips(study_zips, required=False)
    if source.is_file() and source != path:
        source_zips = read_zip_source(source, exclude_map_only=True)["residence_zip"]
        outside = ~cohort["residence_zip"].isin(source_zips)
        if outside.any():
            raise ValueError(f"{outside.sum()} approved ZIPs are absent from {source.name}. "
                             "Reconcile the two rosters before analysis.")
    return cohort


def study_zip_review(study_path, denominator_path):
    zips = read_zip_source(study_path, exclude_map_only=True)
    fields = [name for name in ["residence_zip", "po_name", "county_fips"] if name in zips]
    workbook = pd.read_excel(denominator_path, sheet_name="ZIP review", dtype=str)
    if not {"Residence ZIP", "County FIPS"}.issubset(workbook):
        raise ValueError(f"{denominator_path.name}: ZIP review needs Residence ZIP and County FIPS.")
    workbook = workbook.rename(columns={"Residence ZIP": "residence_zip",
                                        "County FIPS": "denominator_map_county_fips"})
    workbook["residence_zip"] = geography_code(workbook["residence_zip"], "denominator review ZIP")
    return zips[fields].merge(workbook, on="residence_zip", how="left", validate="one_to_one",
                            indicator="denominator_review_match")
