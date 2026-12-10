"""Read and reconcile the project's two aggregate health sources."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from respiratory_study_inputs import find_input, geography_code


ALL_PATIENT_RELATIVE = (Path("FDOH Data") / "Redtide Related Diseases 1116" / "PRODUCTION_RUN"
                        / "02_Reports" / "Study_ZIP_and_Reference_County_Counts.csv")
SELECTED_RELATIVE = (Path("FDOH Data") / "Extracted Diseases 1123" / "Selected_Red_Tide_ZIP_Counts"
                     / "Selected_Records_by_ZIP_Quarter.csv")
EXTRACTION_RELATIVE = (Path("_Selected_Source_Work") / "6d4c2592f464b1c8" / "Reports"
                       / "Quarterly_Selected_Record_Counts.csv")

ZIP = "residence_zip"
KEY = [ZIP, "year", "quarter"]
PERIOD_KEY = ["setting", "year", "quarter"]
HEALTH_KEY = ["setting", *KEY]
SETTINGS = ("ED", "IN")
GROUPS = ("respiratory", "neurological", "gi")
RESPIRATORY = "respiratory_records"
GROUP_RECORDS = [f"{group}_records" for group in GROUPS]
SELECTED_COLUMNS = {setting: {f"{group}_{setting.lower()}_records": f"{group}_records"
                               for group in GROUPS} for setting in SETTINGS}


def selected_count_path(path, required=True):
    cache_copy = path.parent / "_ZIP_Count_Cache" / path.name
    resolved = find_input(path, (cache_copy,), required=False)
    if required and not resolved.is_file():
        raise FileNotFoundError(f"Selected ZIP-quarter counts are missing: {path}. "
                                "Generate Selected_Records_by_ZIP_Quarter.csv with the ZIP counter.")
    return resolved


def selected_zip_totals_path(quarter_path):
    folder = quarter_path.parent
    if folder.name == "_ZIP_Count_Cache":
        folder = folder.parent
    return find_input(folder / "Selected_Records_by_ZIP.csv", required=False)


def read_keys(path, keys, fields):
    frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    aliases = {"zip_code": ZIP, "zipcode": ZIP, "qtr": "quarter"}
    headers = frame.columns.str.strip().str.lower().str.replace(r"[\s-]+", "_", regex=True)
    frame.columns = [aliases.get(header, header) for header in headers]
    if frame.columns.duplicated().any():
        raise ValueError(f"{path.name} has ambiguous column names.")
    absent = sorted(set(keys + fields) - set(frame))
    if absent:
        if path.stem.casefold() == "selected_records_by_zip" and not {"year", "quarter"}.issubset(frame):
            raise ValueError(f"{path.name} is the selected-record summary by ZIP across study years. "
                             "Use the all-patient report and the selected-record report with year and quarter.")
        raise ValueError(f"{path.name} needs columns: {', '.join(absent)}.")
    frame = frame[keys + fields].copy()
    if ZIP in keys:
        frame[ZIP] = geography_code(frame[ZIP], f"{path.name} ZIP")
        if frame[ZIP].str.startswith("00").any() or frame[ZIP].eq("99999").any():
            raise ValueError(f"{path.name} contains non-residence ZIP codes.")
    if "setting" in keys:
        frame["setting"] = frame.setting.str.strip().str.upper()
        if not frame.setting.isin(SETTINGS).all():
            raise ValueError(f"{path.name} has an invalid care-setting label.")
    if "year" in keys:
        frame["year"] = pd.to_numeric(frame.year, errors="coerce")
        frame["quarter"] = pd.to_numeric(
            frame.quarter.str.strip().str.upper().str.removeprefix("Q"), errors="coerce")
        if not frame.year.isin(range(2013, 2024)).all() or not frame.quarter.isin(range(1, 5)).all():
            raise ValueError(f"{path.name} requires years 2013–2023 and quarters 1–4.")
        frame = frame.astype({"year": int, "quarter": int})
    if frame.duplicated(keys).any():
        raise ValueError(f"{path.name} contains duplicate keys for {', '.join(keys)}.")
    return frame


def count_columns(frame, fields, path, allow_blank=False):
    for name in fields:
        source = frame[name].replace(r"^\s*$", np.nan, regex=True)
        observed = pd.to_numeric(source, errors="coerce")
        valid = np.isfinite(observed) & observed.ge(0) & observed.mod(1).eq(0)
        if allow_blank:
            valid = valid | source.isna()
        if not valid.all():
            raise ValueError(f"{path.name} has an invalid count in {name}.")
        frame[name] = observed.astype("Int64")
    return frame


def read_aggregate_health(all_patient_path, selected_path, report_path):
    """Return ZIP-quarter observations and setting-quarter reconciliation."""
    all_patient = count_columns(read_keys(all_patient_path, HEALTH_KEY, ["record_count"]),
                                ["record_count"], all_patient_path).rename(
                                    columns={"record_count": "all_patient_records"})
    columns = [name for setting in SETTINGS for name in SELECTED_COLUMNS[setting]]
    selected = count_columns(read_keys(selected_path, KEY, columns), columns, selected_path,
                             allow_blank=True)
    long = pd.concat([selected[KEY + list(fields)].rename(columns=fields).assign(setting=setting)
                      for setting, fields in SELECTED_COLUMNS.items()], ignore_index=True)

    zips = sorted(set(all_patient[ZIP]) | set(selected[ZIP]))
    keys = pd.DataFrame(product(SETTINGS, zips, range(2013, 2024), range(1, 5)), columns=HEALTH_KEY)
    health = (keys.merge(all_patient, on=HEALTH_KEY, how="left", validate="one_to_one")
              .merge(long, on=HEALTH_KEY, how="left", validate="one_to_one"))
    health["all_patient_observed"] = health.all_patient_records.gt(0).fillna(False)
    individual = health[GROUP_RECORDS].fillna(0)
    health["selected_exceeds_all_patient"] = individual.gt(
        health.all_patient_records.fillna(0), axis="index").any(axis=1)

    quarterly = health.groupby(PERIOD_KEY, as_index=False).agg(
        input_zips=(ZIP, "size"),
        all_patient_zip_quarters=("all_patient_observed", "sum"),
        selected_exceeds_all_patient_zip_quarters=("selected_exceeds_all_patient", "sum"),
        **{field: (field, "sum") for field in ["all_patient_records", *GROUP_RECORDS]},
    )
    quarterly["missing_all_patient_zip_quarters"] = (
        quarterly.input_zips - quarterly.all_patient_zip_quarters)
    expected_names = {"study_zip_records": "all_patient_records", **dict(zip(GROUPS, GROUP_RECORDS))}
    if report_path.is_file():
        reference = count_columns(read_keys(report_path, PERIOD_KEY, list(expected_names)),
                                  expected_names, report_path)
        reference = reference.rename(columns={raw: f"expected_{name}" for raw, name in expected_names.items()})
        quarterly = quarterly.merge(reference, on=PERIOD_KEY, how="left", validate="one_to_one")
    else:
        for name in expected_names.values():
            quarterly[f"expected_{name}"] = pd.Series(pd.NA, index=quarterly.index, dtype="Int64")

    present = quarterly.expected_all_patient_records.notna()
    matches = pd.Series(True, index=quarterly.index)
    for name in expected_names.values():
        matches &= quarterly[name].eq(quarterly[f"expected_{name}"]).fillna(False)
    quarterly["reconciliation_status"] = np.select(
        [quarterly.selected_exceeds_all_patient_zip_quarters.gt(0).to_numpy(dtype=bool),
         (~present).to_numpy(dtype=bool), matches.to_numpy(dtype=bool)],
        ["zip_count_conflict", "reference_missing", "match"], default="total_mismatch",
    )
    health = health.merge(quarterly[PERIOD_KEY + ["reconciliation_status"]],
                          on=PERIOD_KEY, how="left", validate="many_to_one")
    # A checked source quarter and observed all-patient records permit a zero within this extraction.
    verified = health.reconciliation_status.eq("match")
    positive_only = health.reconciliation_status.eq("reference_missing") & health[RESPIRATORY].gt(0).fillna(False)
    health["eligible_source_reporting"] = health.all_patient_observed & (verified | positive_only)
    return health, quarterly


def write_health_source_audits(folder, health, quarters, selected_quarter_path):
    folder.mkdir(parents=True, exist_ok=True)
    health.to_csv(folder / "health_zip_quarter_audit.csv", index=False)
    quarters.to_csv(folder / "health_source_quarter_audit.csv", index=False)
    audit_path = folder / "selected_zip_totals_audit.csv"
    try:
        source = selected_zip_totals_path(selected_quarter_path)
        if not source.is_file():
            pd.DataFrame([{"status": "zip_totals_file_missing", "detail": str(source)}]).to_csv(
                audit_path, index=False)
            return
        columns = [name for setting in SETTINGS for name in SELECTED_COLUMNS[setting]]
        totals = count_columns(read_keys(source, [ZIP], columns), columns, source).set_index(ZIP)
    except (OSError, ValueError) as error:
        pd.DataFrame([{"status": "invalid_zip_totals_file", "detail": str(error)}]).to_csv(
            audit_path, index=False)
        print(f"Selected ZIP totals check needs review. {error}", flush=True)
        return

    audit = []
    for setting, fields in SELECTED_COLUMNS.items():
        present = health.setting.eq(setting) & health[GROUP_RECORDS].notna().any(axis=1)
        summed = (health.loc[present].groupby(ZIP)[GROUP_RECORDS]
                  .sum().rename(columns={name: field for field, name in fields.items()}))
        for field in fields:
            comparison = summed[field].rename("quarter_file_sum").to_frame().join(
                totals[field].rename("zip_file_total"), how="outer")
            difference = comparison.quarter_file_sum.fillna(0) - comparison.zip_file_total.fillna(0)
            audit.append(comparison.assign(count_column=field, difference=difference,
                                           status=np.where(difference.eq(0), "match", "mismatch")))
    comparison = pd.concat(audit).sort_index()
    comparison.to_csv(audit_path)
    print(f"Selected ZIP totals check: {comparison.status.eq('mismatch').sum():,} differing counts.", flush=True)
