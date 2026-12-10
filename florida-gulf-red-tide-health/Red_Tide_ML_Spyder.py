"""Fit and audit Florida Gulf Coast ZIP-quarter encounter models, 2013–2023."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Edit this section in Spyder, then press F5. Paths are relative to DATA_ROOT.
DATA_ROOT = Path(os.environ.get("RED_TIDE_DATA_ROOT", Path.home() / "Red Tide" / "Data"))
ACTION = "inventory"                # inventory, audit, or fit
INPUT_MODE = "separate"              # separate or integrated
OUTPUT_DIR = "ML Models"
COHORT_FILE = "Zip Code/Study_Cohort_292.csv"
COHORT_SHEET = 0
COHORT_RENAME = {}
DENOMINATOR_FILE = "Demographic Data/FDOH_Study_ZIP_Quarter_Denominators_2013_2023.xlsx"
DENOMINATOR_SHEET = "Quarterly denominators"
PANEL_FILE = "Filtered Data/Integrated_ZIP_Quarter_2013_2023.csv"
PANEL_SHEET = 0
PANEL_RENAME = {}                    # Example: {"ZIPCODE": "residence_zip", "QTR": "quarter"}
HEALTH_FILE = "FDOH Data/Extracted Diseases 1123/Health_ZIP_Quarter.csv"
HEALTH_SHEET = 0
HEALTH_RENAME = {}                   # Map approved outcome counts to the fields in OUTCOMES below.
HEALTH_REPORTING_FILE = None         # Optional separate table with ED/IP reporting flags.
VERIFIED_SPARSE_COUNTS = False       # True only for a verified positive-only health export + independent coverage.
DENOMINATOR_SCREEN = "whole_zcta"   # whole_zcta, or reviewed with a denominator_approved field.
EXPECTED_ZIPS = 292                  # Size of approved input list, before denominator/exposure restrictions.
EXPECTED_COUNTIES = 23
OUTCOMES_TO_FIT = ("respiratory_ed", "respiratory_in", "gi_ed", "gi_in",
                   "neurological_ed", "neurological_in")
PRIMARY = "respiratory_ed"
RUN_COUNTY_HOLDOUT = False          # Can also enable with --county-holdout on HPC.
RUN_PANDEMIC_STRESS = False         # Training through 2019, test 2020–2023, separate experiment.
RUN_ASSOCIATION = True              # Primary endpoint only, after prediction evaluation.
WRITE_ROW_OUTPUTS = True           # ZIP-quarter model inputs/predictions may have release restrictions.
SAVE_XGBOOST_MODELS = True          # Save final XGBoost JSON models and their feature layouts.
BLOOM_LAG_QUARTERS = 0               # Change to 1 for the prior-quarter bloom sensitivity run.
MIN_POLLUTION_DAYS = 23              # Document and vary with plausible data coverage.
MIN_BLOOM_PAIRED_DAYS = 1

# Feature names in the integrated panel, or outputs from the separate tables.
# Each feature is an explicit allowlist. Add the exact names of other approved predictors here.
DEMOGRAPHICS = ["pct_age65", "pct_female", "pct_hispanic", "pct_poverty"]
ENVIRONMENT = ["temp_c", "precip_mm", "ozone_ppb", "pm25_ug_m3", "onshore_wind_ms",
               "wind_speed_ms", "sanitation", "influenza_pct", "rsv_pct",
               "ozone_days", "pm25_days", "wind_days"]
BLOOM_FEATURES = ["bloom_log_cells", "bloom_onshore"]
MONITORING_FEATURES = ["bloom_sample_days", "bloom_paired_days"]
ASSOCIATION_ADJUST = ["temp_c", "precip_mm"]  # Add justified covariates for a separate run.
# Optional input tables for INPUT_MODE="separate". CSV and XLSX are supported.
# Values are already aggregated at the declared grain, except AQS and daily exposure below.
SOURCES = [
    {"path": "Demographic Data/Demographics_ZIP_Year.csv", "grain": "zip_year", "columns": DEMOGRAPHICS},
    {"path": "Pecipitation and Temp/PRISM_County_Quarter.csv", "grain": "county_quarter",
     "columns": ["temp_c", "precip_mm"]},
    {"path": "Sanitation Data/Sanitation_County_Quarter.csv", "grain": "county_quarter",
     "columns": ["sanitation"]},
    # {"path": "Filtered Data/Viral_State_Quarter.csv", "grain": "state_quarter",
    #  "columns": ["influenza_pct"], "rename": {"Calendar Year": "year", "Calendar Quarter": "quarter",
    #                                          "Florida Mean Weighted ILI Percent": "influenza_pct"}},
]
OZONE_AQS_FILE = "Ozone/EPA_AQS_Ozone_MDA8_Monitor_Day_2013_2023.csv"
PM25_AQS_FILE = "PM2.5/FDOH_Study_County_AQS_88101_Daily_2013_2023.csv"
EXPOSURE_QUARTER_FILE = "Filtered Data/Bloom_Wind_ZIP_Quarter.csv"
# For separate daily tables, set EXPOSURE_QUARTER_FILE = None. Supply one row per ZIP/date.
BLOOM_DAILY_FILE = "Red Tide Bloom Data/Bloom_ZIP_Day.csv"
WIND_DAILY_FILE = "Wind Data/Wind_ZIP_Day.csv"
INVENTORY_EXTENSIONS = {".csv", ".xls", ".xlsx", ".xlsm", ".xlsb", ".tsv", ".txt",
                        ".nc", ".nc4", ".zip", ".parquet", ".gpkg", ".gdb", ".grib",
                        ".grib2", ".grb", ".shp", ".tif", ".tiff", ".sas7bdat", ".sav"}

START, END, DEVELOPMENT_END = 2013, 2023, 2021
ZIP, COUNTY, YEAR, QUARTER = "residence_zip", "county_fips", "year", "quarter"
KEYS = [ZIP, YEAR, QUARTER]
OUTCOMES = {
    "respiratory_ed": ("respiratory_ed_cases", "ed_reporting_complete"),
    "respiratory_in": ("respiratory_in_cases", "in_reporting_complete"),
    "gi_ed": ("gi_ed_cases", "ed_reporting_complete"),
    "gi_in": ("gi_in_cases", "in_reporting_complete"),
    "neurological_ed": ("neurological_ed_cases", "ed_reporting_complete"),
    "neurological_in": ("neurological_in_cases", "in_reporting_complete"),
}
GRAINS = {
    "zip_quarter": KEYS, "zip_year": [ZIP, YEAR], "zip_static": [ZIP],
    "county_quarter": [COUNTY, YEAR, QUARTER], "county_year": [COUNTY, YEAR],
    "county_static": [COUNTY], "state_quarter": [YEAR, QUARTER],
}
PERSON_TIME = "quarter_person_years_estimate"
STUDY_COUNTY_FIPS = {
    "12005", "12015", "12017", "12021", "12029", "12033", "12037", "12045",
    "12053", "12057", "12065", "12071", "12075", "12081", "12087", "12091",
    "12101", "12103", "12113", "12115", "12123", "12129", "12131",
}
SEED = 20261129
SPLITS = (2017, 2018, 2019, 2020, 2021)
XGB_GRID = (
    {"max_depth": 2, "min_child_weight": 8, "eta": .05, "rounds": 250},
    {"max_depth": 3, "min_child_weight": 12, "eta": .05, "rounds": 350},
    {"max_depth": 4, "min_child_weight": 20, "eta": .04, "rounds": 400},
)


def require(frame, names, label):
    missing = [name for name in names if name not in frame]
    if missing:
        raise ValueError(f"{label} is missing columns: {', '.join(missing)}")


def file_path(root, name):
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(f"{path}\nSet the matching filename at the top of the script. "
                                "ACTION = 'inventory' lists files visible under DATA_ROOT.")
    return path


def write_inventory(root, output, input_mode):
    """List files by source folder and check the paths required for the selected input mode."""
    records = []
    results_dir = output.parent.resolve()
    for directory, subfolders, filenames in os.walk(root):
        folder = Path(directory)
        databases = [name for name in subfolders if Path(name).suffix.lower() == ".gdb"]
        subfolders[:] = sorted(name for name in subfolders if name not in databases
                               and (folder / name).resolve() != results_dir)
        for name in sorted([*filenames, *databases]):
            path = (folder / name).relative_to(root)
            if path.suffix.lower() in INVENTORY_EXTENSIONS:
                records.append({"source_folder": path.parts[0] if len(path.parts) > 1 else ".",
                                "relative_path": path.as_posix(), "extension": path.suffix.lower()})
    pd.DataFrame(records, columns=["source_folder", "relative_path", "extension"]).to_csv(
        output / "data_file_inventory.csv", index=False)

    settings = {"COHORT_FILE": COHORT_FILE, "DENOMINATOR_FILE": DENOMINATOR_FILE}
    if input_mode == "integrated":
        settings["PANEL_FILE"] = PANEL_FILE
    else:
        settings.update(HEALTH_FILE=HEALTH_FILE, HEALTH_REPORTING_FILE=HEALTH_REPORTING_FILE,
                        OZONE_AQS_FILE=OZONE_AQS_FILE, PM25_AQS_FILE=PM25_AQS_FILE)
        settings.update({f"SOURCES[{i}]": spec["path"] for i, spec in enumerate(SOURCES)})
        if EXPOSURE_QUARTER_FILE:
            settings["EXPOSURE_QUARTER_FILE"] = EXPOSURE_QUARTER_FILE
        else:
            settings.update(BLOOM_DAILY_FILE=BLOOM_DAILY_FILE, WIND_DAILY_FILE=WIND_DAILY_FILE)

    paths = pd.DataFrame([
        {"setting": setting, "configured_path": str(path),
         "found": (root / path).is_file()}
        for setting, path in settings.items() if path
    ])
    paths.to_csv(output / "configured_input_paths.csv", index=False)
    print(f"Listed {len(records):,} entries in {output / 'data_file_inventory.csv'}.", flush=True)
    print(paths.to_string(index=False), flush=True)


def read_table(root, name, sheet=0, rename=None):
    path = file_path(root, name)
    if path.suffix.lower() in {".xlsx", ".xlsm"}:
        frame = pd.read_excel(path, dtype=str, sheet_name=sheet)
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig", low_memory=False)
    else:
        raise ValueError(f"Use CSV or XLSX for {path.name}.")
    frame.columns = frame.columns.astype(str).str.strip()
    frame = frame.rename(columns=rename or {})
    if frame.columns.duplicated().any():
        raise ValueError(f"{path.name}: duplicate header after applying column mapping.")
    return frame


def number(series, label):
    raw = series.astype("string").str.strip().replace("", pd.NA)
    values = pd.to_numeric(raw, errors="coerce").astype(float)
    if (raw.notna() & ~np.isfinite(values)).any():
        raise ValueError(f"{label}: expected numeric values or blank cells.")
    return values


def flags(series, label):
    raw = series.astype("string").str.strip().str.lower().replace("", pd.NA)
    translated = raw.map({"yes": True, "true": True, "1": True, "1.0": True,
                          "no": False, "false": False, "0": False, "0.0": False})
    if (raw.notna() & translated.isna()).any():
        raise ValueError(f"{label}: use true/false, yes/no, or 1/0.")
    return translated.astype("boolean")


def geographic_code(series, label, width=5):
    raw = series.astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)
    if not raw.str.fullmatch(rf"[0-9]{{1,{width}}}").fillna(False).all():
        raise ValueError(f"{label}: every key must be a {width}-digit numeric code.")
    return raw.str.zfill(width)


def unique(frame, keys, label):
    duplicated = int(frame.duplicated(keys, keep=False).sum())
    if duplicated:
        raise ValueError(f"{label}: {duplicated} rows have repeated {keys}. Resolve before joining.")


def normalize_keys(frame, keys, label):
    require(frame, keys, label)
    frame = frame.copy()
    for column in set(keys) & {ZIP, COUNTY}:
        frame[column] = geographic_code(frame[column], f"{label}.{column}")
    for column in set(keys) & {YEAR, QUARTER}:
        values = number(frame[column], f"{label}.{column}")
        if values.isna().any() or not (values % 1 == 0).all():
            raise ValueError(f"{label}.{column}: expected integer keys.")
        frame[column] = values.astype(int)
    if QUARTER in keys and not frame[QUARTER].between(1, 4).all():
        raise ValueError(f"{label}: quarter must be 1 through 4.")
    if YEAR in keys:
        frame = frame.loc[frame[YEAR].between(START, END)].copy()
    unique(frame, keys, label)
    return frame


def load_cohort(root):
    cohort = normalize_keys(read_table(root, COHORT_FILE, COHORT_SHEET, COHORT_RENAME), [ZIP], "Approved cohort")
    require(cohort, [COUNTY], "Approved cohort")
    cohort[COUNTY] = geographic_code(cohort[COUNTY], COUNTY)
    if cohort[ZIP].str.startswith("00").any() or not cohort[COUNTY].isin(STUDY_COUNTY_FIPS).all():
        raise ValueError("Approved cohort contains a map-only ZIP or a FIPS outside the 23 study counties.")
    if EXPECTED_ZIPS and len(cohort) != EXPECTED_ZIPS:
        raise ValueError(f"Approved cohort has {len(cohort)} ZIPs. Expected {EXPECTED_ZIPS}. "
                         "Use the intended eligible ZIP list and confirm its provenance.")
    if EXPECTED_COUNTIES and cohort[COUNTY].nunique() != EXPECTED_COUNTIES:
        raise ValueError(f"Approved cohort represents {cohort[COUNTY].nunique()} counties. "
                         f"Expected {EXPECTED_COUNTIES}. Check the cohort and county crosswalk.")
    if "coastal_zone" not in cohort:
        cohort["coastal_zone"] = "Unspecified"
    return cohort[[ZIP, COUNTY, "coastal_zone"]]


def add_table(panel, right, keys, columns, label, joins):
    require(right, [*keys, *columns], label)
    if set(columns) & set(panel):
        raise ValueError(f"{label}: columns already assigned: {set(columns) & set(panel)}.")
    right = right[[*keys, *columns]]
    panel = panel.merge(right, on=keys, how="left", validate="many_to_one", indicator=True)
    joins.append({"source": label, "source_rows": len(right), "panel_rows": len(panel),
                  "matched_panel_rows": int(panel["_merge"].eq("both").sum())})
    return panel.drop(columns="_merge")


def load_denominators(root, cohort):
    den = normalize_keys(read_table(root, DENOMINATOR_FILE, DENOMINATOR_SHEET), KEYS, "ACS")
    require(den, ["acs_5yr_population", PERSON_TIME], "ACS")
    den = den.loc[den[ZIP].isin(cohort[ZIP])].copy()
    for column in ("acs_5yr_population", PERSON_TIME):
        den[column] = number(den[column], f"ACS.{column}")
    positive = den["acs_5yr_population"].gt(0) & den[PERSON_TIME].gt(0)
    if DENOMINATOR_SCREEN == "whole_zcta":
        column = "whole_zcta_11yr_candidate"
        if column in den:
            eligible = flags(den[column], column).fillna(False)
        else:
            require(den, ["study_county_geography"], "ACS")
            eligible = den["study_county_geography"].eq("Inside study counties")
            by_zip = (positive & eligible).groupby(den[ZIP]).sum().eq(44)
            eligible = den[ZIP].map(by_zip).fillna(False)
    elif DENOMINATOR_SCREEN == "reviewed":
        require(den, ["denominator_approved"], "ACS")
        eligible = flags(den["denominator_approved"], "denominator_approved").fillna(False)
    else:
        raise ValueError("DENOMINATOR_SCREEN must be whole_zcta or reviewed.")
    den["denominator_ok"] = positive & eligible
    extras = [c for c in ["zcta_boundary_vintage", "study_map_county_check", "study_map_county_fips",
                           "population_change_2020_to_2021_percent"] if c in den]
    return den[[*KEYS, "acs_5yr_population", PERSON_TIME, "denominator_ok", *extras]]


def daily_keys(frame, geography, label):
    require(frame, [geography, "date"], label)
    frame = frame.copy()
    frame[geography] = geographic_code(frame[geography], f"{label}.{geography}")
    dates = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
    if dates.isna().any() or not dates.dt.normalize().eq(dates).all():
        raise ValueError(f"{label}: date must identify a whole local day.")
    frame["date"] = dates
    frame[YEAR], frame[QUARTER] = dates.dt.year, dates.dt.quarter
    return frame.loc[frame[YEAR].between(START, END)].copy()


def pollution_quarter(root, name, pollutant):
    frame = read_table(root, name).rename(columns={"Date Local": "date", "County FIPS": COUNTY})
    if pollutant == "ozone":
        value, target = "Ozone MDA8 ppb", "ozone_ppb"
        require(frame, [value, "AQS Site ID"], "Ozone AQS")
    else:
        value, target = "Arithmetic Mean", "pm25_ug_m3"
        require(frame, [value, "AQS Site ID", "State Code", "County Code", "Parameter Code",
                        "Sample Duration", "Units of Measure"], "PM2.5 AQS")
        frame = frame.loc[frame["Parameter Code"].eq("88101")
                          & frame["Sample Duration"].isin(["24 HOUR", "24-HR BLK AVG"])
                          & frame["Units of Measure"].str.contains("Micrograms/cubic meter", case=False, na=False)].copy()
        frame[COUNTY] = (geographic_code(frame["State Code"], "AQS State Code", 2)
                         + geographic_code(frame["County Code"], "AQS County Code", 3))
        frame["_duration"] = frame["Sample Duration"].map({"24 HOUR": 0, "24-HR BLK AVG": 1})
    frame = daily_keys(frame, COUNTY, pollutant)
    frame[target] = number(frame[value], value)
    frame = frame.dropna(subset=[target])
    site_day = [COUNTY, YEAR, QUARTER, "date", "AQS Site ID"]
    if pollutant == "pm25":
        frame = frame.loc[frame["_duration"].eq(frame.groupby(site_day)["_duration"].transform("min"))]
    distinct_sites = frame.groupby(site_day, as_index=False)[target].median()
    county_day = distinct_sites.groupby([COUNTY, YEAR, QUARTER, "date"], as_index=False)[target].mean()
    days = f"{pollutant}_days"
    result = county_day.groupby([COUNTY, YEAR, QUARTER], as_index=False).agg(
        **{target: (target, "mean"), days: (target, "size")})
    result.loc[result[days].lt(MIN_POLLUTION_DAYS), target] = np.nan
    return result


def exposure_quarter(root):
    if EXPOSURE_QUARTER_FILE:
        return normalize_keys(read_table(root, EXPOSURE_QUARTER_FILE), KEYS, "Bloom–wind quarter")
    bloom = daily_keys(read_table(root, BLOOM_DAILY_FILE), ZIP, "Daily bloom")
    wind = daily_keys(read_table(root, WIND_DAILY_FILE), ZIP, "Daily wind")
    day_keys = [ZIP, "date"]
    unique(bloom, day_keys, "Daily bloom")
    unique(wind, day_keys, "Daily wind")
    require(bloom, ["bloom_cells_l"], "Daily bloom")
    bloom["bloom_cells_l"] = number(bloom["bloom_cells_l"], "bloom_cells_l")
    if bloom["bloom_cells_l"].lt(0).any():
        raise ValueError("bloom_cells_l: use nonnegative values or blank for unsampled.")
    if "onshore_wind_ms" not in wind:
        vectors = ["u10_ms", "v10_ms", "landward_east", "landward_north"]
        require(wind, vectors, "Daily wind")
        wind[vectors] = wind[vectors].apply(lambda s: number(s, s.name))
        norm = np.hypot(wind["landward_east"], wind["landward_north"]).dropna()
        if not np.isclose(norm, 1, atol=.02).all():
            raise ValueError("Daily wind: landward normals must be unit vectors.")
        wind["onshore_wind_ms"] = (wind["u10_ms"] * wind["landward_east"]
                                   + wind["v10_ms"] * wind["landward_north"])
        wind["wind_speed_ms"] = np.hypot(wind["u10_ms"], wind["v10_ms"])
    wind["onshore_wind_ms"] = number(wind["onshore_wind_ms"], "onshore_wind_ms")
    wind_fields = ["onshore_wind_ms"]
    if "wind_speed_ms" in wind:
        wind["wind_speed_ms"] = number(wind["wind_speed_ms"], "wind_speed_ms")
        wind_fields.append("wind_speed_ms")
    bloom["bloom_log_cells"] = np.log1p(bloom["bloom_cells_l"])
    paired = bloom.merge(wind[[*day_keys, "onshore_wind_ms"]], on=day_keys, how="left", validate="one_to_one")
    paired["bloom_onshore"] = paired["bloom_log_cells"] * paired["onshore_wind_ms"].clip(lower=0)
    bloom_q = paired.groupby(KEYS, as_index=False).agg(
        bloom_log_cells=("bloom_log_cells", "mean"), bloom_sample_days=("bloom_log_cells", "count"),
        bloom_onshore=("bloom_onshore", "mean"), bloom_paired_days=("bloom_onshore", "count"),
    )
    wind_q = wind.groupby(KEYS, as_index=False).agg(
        **{c: (c, "mean") for c in wind_fields}, wind_days=("onshore_wind_ms", "count"))
    return wind_q.merge(bloom_q, on=KEYS, how="outer", validate="one_to_one")


def build_panel(root, endpoints, input_mode):
    cohort = load_cohort(root)
    quarter_grid = pd.DataFrame([(y, q) for y in range(START, END + 1) for q in range(1, 5)],
                                columns=[YEAR, QUARTER])
    panel = cohort.merge(quarter_grid, how="cross")
    joins = []
    den = load_denominators(root, cohort)
    panel = add_table(panel, den, KEYS, [c for c in den if c not in KEYS], "ACS", joins)
    counts = [OUTCOMES[k][0] for k in endpoints]
    statuses = sorted({OUTCOMES[k][1] for k in endpoints})
    if input_mode == "integrated":
        if HEALTH_REPORTING_FILE or VERIFIED_SPARSE_COUNTS:
            raise ValueError("Separate coverage/positive-only exports require INPUT_MODE = 'separate'.")
        merged = normalize_keys(read_table(root, PANEL_FILE, PANEL_SHEET, PANEL_RENAME), KEYS, "Integrated input")
        geo_check = merged.merge(cohort[[ZIP, COUNTY]], on=ZIP, suffixes=("_source", "_approved"))
        if f"{COUNTY}_source" in geo_check:
            source_code = geographic_code(geo_check[f"{COUNTY}_source"], "Integrated county_fips")
            if not source_code.eq(geo_check[f"{COUNTY}_approved"]).all():
                raise ValueError("Integrated county FIPS conflicts with the approved cohort map.")
        features = [c for c in (*DEMOGRAPHICS, *ENVIRONMENT, *MONITORING_FEATURES, *BLOOM_FEATURES) if c in merged]
        panel = add_table(panel, merged, KEYS, counts + statuses + features, "Integrated inputs", joins)
    elif input_mode == "separate":
        health = normalize_keys(read_table(root, HEALTH_FILE, HEALTH_SHEET, HEALTH_RENAME), KEYS, "Health counts")
        health["_health_key_present"] = True
        health_columns = counts + ["_health_key_present"]
        if HEALTH_REPORTING_FILE:
            coverage = normalize_keys(read_table(root, HEALTH_REPORTING_FILE), KEYS, "Health reporting")
            panel = add_table(panel, coverage, KEYS, statuses, "Health reporting", joins)
        else:
            health_columns += statuses
        if VERIFIED_SPARSE_COUNTS and not HEALTH_REPORTING_FILE:
            raise ValueError("Positive-only counts require an independent HEALTH_REPORTING_FILE.")
        panel = add_table(panel, health, KEYS, health_columns, "Health counts", joins)
        for specification in SOURCES:
            columns = specification["columns"]
            keys = GRAINS[specification["grain"]]
            table = normalize_keys(read_table(root, specification["path"], specification.get("sheet", 0),
                                              specification.get("rename")), keys, specification["path"])
            panel = add_table(panel, table, keys, columns, specification["path"], joins)
        for name, pollutant in ((OZONE_AQS_FILE, "ozone"), (PM25_AQS_FILE, "pm25")):
            if name:
                p = pollution_quarter(root, name, pollutant)
                keys = [COUNTY, YEAR, QUARTER]
                panel = add_table(panel, p, keys, [c for c in p if c not in keys], pollutant, joins)
        exposure = exposure_quarter(root)
        exposure_columns = (*BLOOM_FEATURES, *MONITORING_FEATURES, "onshore_wind_ms", "wind_speed_ms", "wind_days")
        panel = add_table(panel, exposure, KEYS, [c for c in exposure_columns if c in exposure], "Bloom–wind", joins)
    else:
        raise ValueError("INPUT_MODE must be integrated or separate.")

    require(panel, BLOOM_FEATURES + ["bloom_paired_days", "onshore_wind_ms"], "Model inputs")
    for c in (*counts, *DEMOGRAPHICS, *ENVIRONMENT, *MONITORING_FEATURES, *BLOOM_FEATURES):
        if c in panel:
            panel[c] = number(panel[c], c)
    for c in statuses:
        panel[c] = flags(panel[c], c)
    for endpoint in endpoints:
        count, reported = OUTCOMES[endpoint]
        if (panel[count].dropna().mod(1).ne(0) | panel[count].dropna().lt(0)).any():
            raise ValueError(f"{count}: observed encounter counts must be nonnegative integers.")
        if VERIFIED_SPARSE_COUNTS:
            zero = panel["_health_key_present"].isna() & panel[reported].eq(True).fillna(False)
            panel.loc[zero, count] = 0
    for c in (*BLOOM_FEATURES, *MONITORING_FEATURES):
        if c in panel and panel[c].lt(0).any():
            raise ValueError(f"{c}: expected nonnegative values or blank.")
    if "bloom_sample_days" in panel:
        both = panel[["bloom_sample_days", "bloom_paired_days"]].notna().all(axis=1)
        if panel.loc[both, "bloom_paired_days"].gt(panel.loc[both, "bloom_sample_days"]).any():
            raise ValueError("Paired bloom–wind days exceed sampled days for some ZIP-quarters.")
    date = pd.PeriodIndex.from_fields(year=panel[YEAR], quarter=panel[QUARTER], freq="Q")
    days = (date.end_time.normalize() - date.start_time).days + 1
    for c in (*MONITORING_FEATURES, "wind_days", "pm25_days", "ozone_days"):
        if c in panel and (panel[c].gt(days) | panel[c].lt(0) | panel[c].fillna(0).mod(1).ne(0)).any():
            raise ValueError(f"{c}: observed-day count falls outside the possible days in the quarter.")
    panel["time_index"] = (panel[YEAR] - START) * 4 + panel[QUARTER] - 1
    panel["pandemic_2020_2021"] = panel[YEAR].between(2020, 2021).astype(int)
    if BLOOM_LAG_QUARTERS:
        cols = [c for c in BLOOM_FEATURES + MONITORING_FEATURES if c in panel]
        panel = panel.sort_values(KEYS).reset_index(drop=True)
        panel[cols] = panel.groupby(ZIP, sort=False)[cols].shift(BLOOM_LAG_QUARTERS)
    panel["exposure_ok"] = (panel[BLOOM_FEATURES + ["onshore_wind_ms"]].notna().all(axis=1)
                            & panel["bloom_paired_days"].ge(MIN_BLOOM_PAIRED_DAYS))
    panel["denominator_ok"] = panel["denominator_ok"].astype("boolean").fillna(False)
    return panel, pd.DataFrame(joins)


def audited_rows(panel, endpoints, output):
    audits, usable = [], {}
    for endpoint in endpoints:
        count, status = OUTCOMES[endpoint]
        reported = panel[status].fillna(False)
        health_ok = reported & panel[count].notna()
        eligible = health_ok & panel["denominator_ok"] & panel["exposure_ok"]
        usable[endpoint] = eligible
        coverage = panel[[YEAR, QUARTER]].assign(
            rows=1, reported=reported.astype(int), verified_counts=health_ok.astype(int),
            verified_zeros=(health_ok & panel[count].eq(0)).astype(int),
            denominator_eligible=panel["denominator_ok"].astype(int),
            paired_exposure=panel["exposure_ok"].astype(int), eligible=eligible.astype(int))
        audits.append(coverage.groupby([YEAR, QUARTER], as_index=False).sum().assign(outcome=endpoint))
    audit = pd.concat(audits, ignore_index=True)
    audit.to_csv(output / "eligibility_by_quarter.csv", index=False)
    fields = [c for c in dict.fromkeys(DEMOGRAPHICS + ENVIRONMENT + BLOOM_FEATURES + MONITORING_FEATURES)
              if c in panel]
    panel.groupby(YEAR)[fields].count().to_csv(output / "covariate_nonmissing_by_year.csv")
    pd.DataFrame({"configured_feature": list(dict.fromkeys(DEMOGRAPHICS + ENVIRONMENT + BLOOM_FEATURES
                                                          + MONITORING_FEATURES)),
                  "present": [f in fields for f in dict.fromkeys(DEMOGRAPHICS + ENVIRONMENT + BLOOM_FEATURES
                                                                + MONITORING_FEATURES)]}).to_csv(
                      output / "configured_features.csv", index=False)
    county = panel[[ZIP, COUNTY, "coastal_zone"]].drop_duplicates()
    county.groupby([COUNTY, "coastal_zone"], dropna=False)[ZIP].size().rename("n_zips").to_csv(
        output / "approved_cohort_counties.csv")
    toggle = "study_map_county_fips"
    if toggle in panel:
        fips = panel[toggle].astype("string").str.strip()
        mismatch = fips.str.fullmatch(r"[0-9]{5}").fillna(False) & fips.ne(panel[COUNTY]).fillna(False)
        (panel.loc[mismatch, [ZIP, COUNTY, toggle]].drop_duplicates()
         .to_csv(output / "approved_vs_old_workbook_county_flags.csv", index=False))
    if "study_map_county_check" in panel:
        flagged = panel["study_map_county_check"].eq("Mapped county outside ZCTA land")
        panel.loc[flagged, [ZIP, COUNTY, "study_map_county_check"]].drop_duplicates().to_csv(
            output / "original_workbook_county_geography_flags.csv", index=False)
    absent = [c for c in ["temp_c", "precip_mm", "pm25_ug_m3", "ozone_ppb", "sanitation"] if c not in fields]
    if absent:
        print(f"Optional environmental inputs to review: {', '.join(absent)}", flush=True)
    print(audit.groupby("outcome")[["rows", "verified_counts", "denominator_eligible",
                                    "paired_exposure", "eligible"]].sum().to_string(), flush=True)
    return usable


class InsufficientData(ValueError):
    """The selected cohort does not support this model or split."""


def model_features(panel):
    common = ["time_index", QUARTER, COUNTY, "coastal_zone", "pandemic_2020_2021"]
    common += [c for c in DEMOGRAPHICS if c in panel]
    # Monitoring effort is present in M1 and M2 for a matched incremental comparison.
    extended = common + [c for c in ENVIRONMENT + MONITORING_FEATURES if c in panel]
    return {"M0_season_population": common, "M1_environment": extended,
            "M2_bloom": extended + BLOOM_FEATURES}


@dataclass
class Encoder:
    columns: list
    category_levels: dict

    @classmethod
    def from_training(cls, train, features):
        levels = {c: sorted(train[c].dropna().astype(str).unique())
                  for c in features if c in {COUNTY, ZIP, "coastal_zone", QUARTER}}
        return cls(features, levels)

    def transform(self, frame):
        encoded = {}
        for column in self.columns:
            if column in self.category_levels:
                values = frame[column].astype("string")
                for level in self.category_levels[column]:
                    encoded[f"{column}={level}"] = values.eq(level).fillna(False).astype(float)
            else:
                encoded[column] = frame[column].astype(float)
        return pd.DataFrame(encoded, index=frame.index)


class NBDesign:
    def __init__(self, train, features, bloom_wind_interaction=False):
        from scipy.linalg import qr
        from sklearn.preprocessing import SplineTransformer

        self.encoder = Encoder.from_training(train, features)
        self.splines = {}
        self.medians, self.scales = {}, {}
        self.missing = []
        self.interaction = bloom_wind_interaction
        encoded = self.encoder.transform(train)
        for c in encoded:
            x = encoded[c].dropna()
            if x.empty:
                continue
            self.medians[c] = float(x.median())
            self.scales[c] = float(x.std(ddof=0)) or 1.
            if encoded[c].isna().any():
                self.missing.append(c)
            if c in {"time_index", "bloom_log_cells"} and x.nunique() >= 5:
                self.splines[c] = SplineTransformer(n_knots=4, degree=3, include_bias=False,
                                                    extrapolation="linear").fit(x.to_numpy()[:, None])
        matrix = self._design(train)
        _, r, pivots = qr(matrix.to_numpy(), mode="economic", pivoting=True, check_finite=True)
        diagonal = np.abs(np.diag(r))
        keep = int(np.sum(diagonal > max(matrix.shape) * np.finfo(float).eps * diagonal[0]))
        self.keep = matrix.columns[sorted(pivots[:keep])].tolist()

    def _design(self, frame):
        encoded = self.encoder.transform(frame)
        columns = {"intercept": np.ones(len(frame))}
        for c, median in self.medians.items():
            x = encoded[c].fillna(median).to_numpy()
            if c in self.splines:
                for j, basis in enumerate(self.splines[c].transform(x[:, None]).T):
                    columns[f"{c}_spline_{j}"] = basis
            else:
                columns[c] = (x - median) / self.scales[c]
            if c in self.missing:
                columns[f"{c}_missing"] = encoded[c].isna().to_numpy(dtype=float)
        if self.interaction:
            if ("onshore_wind_ms" not in columns
                or not any(c == "bloom_log_cells" or c.startswith("bloom_log_cells_spline_") for c in columns)):
                raise InsufficientData("Bloom–wind association design lacks usable wind or bloom values.")
            for c in list(columns):
                if c == "bloom_log_cells" or c.startswith("bloom_log_cells_spline_"):
                    columns[f"{c}_x_wind"] = columns[c] * columns["onshore_wind_ms"]
        return pd.DataFrame(columns, index=frame.index)

    def transform(self, frame):
        return self._design(frame)[self.keep]


def offset(frame):
    # Scaling places the reference rate on an encounters-per-1,000-person-years basis.
    return np.log(frame[PERSON_TIME].to_numpy(dtype=float) / 1000.)


def fit_nb(frame, target, features, association=False):
    import statsmodels.api as sm

    design = NBDesign(frame, features, bloom_wind_interaction=association)
    x = design.transform(frame)
    y = frame[target].to_numpy()
    if len(frame) <= len(x.columns) + 10:
        raise InsufficientData("Too few rows for the negative-binomial spline design.")
    exposure = offset(frame)
    start = sm.GLM(y, x, offset=exposure, family=sm.families.Poisson()).fit(maxiter=100)
    mu = np.asarray(start.fittedvalues)
    if not start.converged or not np.isfinite(mu).all():
        raise InsufficientData("The Poisson dispersion-initialization fit did not converge.")
    # Moment estimate of NB2 dispersion with a degrees-of-freedom correction.
    pearson = np.sum((y - mu) ** 2 / np.maximum(mu, 1e-12))
    alpha = max(float((pearson - (len(y) - len(x.columns))) / max(mu.sum(), 1e-12)), 1e-6)
    model = sm.GLM(y, x, offset=exposure, family=sm.families.NegativeBinomial(alpha=alpha))
    kwargs = {"cov_type": "cluster", "cov_kwds": {"groups": frame[COUNTY].astype(str)}} if association else {}
    result = model.fit(maxiter=150, **kwargs)
    if not result.converged or not np.isfinite(result.params).all():
        raise InsufficientData("The negative-binomial spline fit did not converge.")
    return result, design, alpha


def deviance_rows(observed, predicted):
    from scipy.special import xlogy
    y, mu = np.asarray(observed, dtype=float), np.clip(np.asarray(predicted, dtype=float), 1e-8, None)
    return 2 * (xlogy(y, y / mu) - y + mu)


def scores(frame):
    y, p = frame["observed"].to_numpy(), frame["predicted"].to_numpy()
    return pd.Series({"n": len(frame), "n_zips": frame[ZIP].nunique(),
                      "n_counties": frame[COUNTY].nunique(),
                      "mae": np.mean(np.abs(y - p)), "rmse": np.sqrt(np.mean((y - p) ** 2)),
                      "mean_poisson_deviance": np.mean(deviance_rows(y, p)),
                      "observed_total": y.sum(), "predicted_total": p.sum(),
                      "observed_over_predicted": y.sum() / max(p.sum(), 1e-12)})


def seasonal_prediction(train, test, target):
    data = test[[ZIP, COUNTY, QUARTER, PERSON_TIME]].copy()
    for col, keys in (("_zip_rate", [ZIP, QUARTER]), ("_county_rate", [COUNTY, QUARTER]),
                      ("_quarter_rate", [QUARTER])):
        group = train.groupby(keys, dropna=False)[[target, PERSON_TIME]].sum()
        rate = (group[target] / group[PERSON_TIME]).rename(col).reset_index()
        data = data.merge(rate, on=keys, how="left", validate="many_to_one")
    rate = data[["_zip_rate", "_county_rate", "_quarter_rate"]].bfill(axis=1).iloc[:, 0]
    rate = rate.fillna(train[target].sum() / train[PERSON_TIME].sum())
    return np.clip(rate.to_numpy() * data[PERSON_TIME].to_numpy(), 1e-8, None)


def dmatrix(encoder, frame, threads, target=None):
    import xgboost as xgb

    return xgb.DMatrix(encoder.transform(frame).to_numpy(dtype=np.float32),
                       label=None if target is None else frame[target].to_numpy(dtype=np.float32),
                       base_margin=offset(frame), missing=np.nan, nthread=threads)


def boost(train_matrix, parameters, threads):
    import xgboost as xgb

    params = dict(parameters)
    rounds = params.pop("rounds")
    params.update(objective="count:poisson", tree_method="hist", device="cpu", eval_metric="poisson-nloglik",
                  subsample=.9, colsample_bytree=.9, seed=SEED, nthread=threads)
    return xgb.train(params, train_matrix, num_boost_round=rounds)


def select_boosting(train, target, features, threads):
    cv_blocks = []
    for year in SPLITS:
        history, validation = train.loc[train[YEAR].lt(year)], train.loc[train[YEAR].eq(year)]
        if history.empty or validation.empty or history[target].sum() == 0:
            continue
        encoder = Encoder.from_training(history, features)
        cv_blocks.append((year, dmatrix(encoder, history, threads, target), dmatrix(encoder, validation, threads),
                          validation[target].to_numpy()))
    if len(cv_blocks) < 2:
        raise InsufficientData("Rolling hyperparameter selection needs at least two usable validation years.")
    trials = []
    for idx, parameters in enumerate(XGB_GRID):
        for year, train_matrix, valid_matrix, observed in cv_blocks:
            estimate = boost(train_matrix, parameters, threads).predict(valid_matrix)
            trials.append({"candidate": idx, "validation_year": year, "n": len(observed),
                           "mean_poisson_deviance": deviance_rows(observed, estimate).mean(), **parameters})
    report = pd.DataFrame(trials)
    # Each validation year has equal influence on the selected configuration.
    selected = int(report.groupby("candidate")["mean_poisson_deviance"].mean().idxmin())
    report["selected"] = report["candidate"].eq(selected)
    return XGB_GRID[selected], report


def fit_scenario(train, test, target, groups, threads, label, output, endpoint, save=False, nb=True):
    if len(train) < 30 or test.empty or train[target].sum() <= 0:
        raise InsufficientData(f"{label}: too few training or test rows, or no training events.")
    columns = KEYS + [COUNTY, "coastal_zone", PERSON_TIME]
    base = test[columns].assign(observed=test[target].to_numpy(), outcome=endpoint, validation=label)
    result = [base.assign(model="seasonal", feature_set="M0_season_population",
                          predicted=seasonal_prediction(train, test, target))]
    diagnostics, tuning = [], []
    for group, features in groups.items():
        print(f"{endpoint} | {label} | {group} | train {len(train):,} test {len(test):,}", flush=True)
        params, scores_cv = select_boosting(train, target, features, threads)
        tuning.append(scores_cv.assign(outcome=endpoint, validation=label, feature_set=group))
        encoder = Encoder.from_training(train, features)
        model = boost(dmatrix(encoder, train, threads, target), params, threads)
        prediction = np.clip(model.predict(dmatrix(encoder, test, threads)), 1e-8, None)
        result.append(base.assign(model="xgboost", feature_set=group, predicted=prediction))
        if save:
            folder = output / "models"
            folder.mkdir(exist_ok=True)
            path = folder / f"{endpoint}_{group}"
            model.save_model(path.with_suffix(".json"))
            path.with_suffix(".features.json").write_text(json.dumps(
                {"input_columns": encoder.columns, "category_levels": encoder.category_levels,
                 "ordered_features": encoder.transform(train.iloc[:0]).columns.tolist(),
                 "base_margin": f"log({PERSON_TIME} / 1000)", "hyperparameters": params}, indent=2))
        if nb:
            try:
                fitted, design, alpha = fit_nb(train, target, features)
                nb_prediction = fitted.predict(design.transform(test), offset=offset(test))
                if not np.isfinite(nb_prediction).all():
                    raise InsufficientData("Nonfinite negative-binomial predictions.")
                result.append(base.assign(model="negative_binomial_spline", feature_set=group,
                                          predicted=np.clip(nb_prediction, 1e-8, None)))
                diagnostics.append({"outcome": endpoint, "validation": label, "feature_set": group,
                                    "nb2_alpha": alpha, "status": "ok"})
            except (InsufficientData, np.linalg.LinAlgError, FloatingPointError) as exc:
                diagnostics.append({"outcome": endpoint, "validation": label,
                                    "feature_set": group, "status": str(exc)})
    return pd.concat(result, ignore_index=True), tuning, diagnostics


def association_analysis(frame, target, output):
    from scipy.stats import t

    bloom, wind = "bloom_log_cells", "onshore_wind_ms"
    absent = [c for c in (bloom, wind, *ASSOCIATION_ADJUST) if c not in frame]
    if absent:
        raise InsufficientData(f"Missing association adjustment fields: {', '.join(absent)}.")
    analysis = frame.dropna(subset=[bloom, wind, *ASSOCIATION_ADJUST]).copy()
    clusters = analysis[COUNTY].nunique()
    if clusters < 5 or len(analysis) < 60:
        raise InsufficientData("The complete-case association sample is too small for county-clustered intervals.")
    # ZIP fixed effects absorb time-constant ZIP characteristics and the county main effect.
    features = [ZIP, QUARTER, "time_index", "pandemic_2020_2021", bloom, wind, *ASSOCIATION_ADJUST]
    fitted, design, alpha = fit_nb(analysis, target, list(dict.fromkeys(features)), association=True)
    low, high = analysis[bloom].quantile([.25, .75])
    if low >= high:
        raise InsufficientData("Bloom quartiles tie in the association sample. Specify supported contrasts before fitting.")
    reference = analysis.iloc[[0]].copy()
    rows = []
    for p in (.25, .75):
        wind_value = analysis[wind].quantile(p)
        index = design.transform(pd.concat([reference.assign(**{wind: wind_value, bloom: v})
                                            for v in (low, high)], ignore_index=True)).to_numpy()
        contrast = index[1] - index[0]
        beta = float(contrast @ fitted.params.to_numpy())
        variance = float(contrast @ fitted.cov_params().to_numpy() @ contrast)
        if not np.isfinite(variance) or variance < 0 or np.allclose(contrast, 0):
            raise InsufficientData("The association contrast is unsupported or has an invalid covariance.")
        half_width = t.ppf(.975, clusters - 1) * np.sqrt(variance)
        rows.append({"bloom_low_log1p": low, "bloom_high_log1p": high, "wind_percentile": p,
                     "onshore_wind_ms": wind_value, "rate_ratio": np.exp(beta),
                     "ci95_low": np.exp(beta - half_width), "ci95_high": np.exp(beta + half_width),
                     "rows": len(analysis), "zips": analysis[ZIP].nunique(), "counties": clusters,
                     "nb2_alpha": alpha, "adjusted_for": ", ".join(ASSOCIATION_ADJUST),
                     "bloom_lag_quarters": BLOOM_LAG_QUARTERS})
    pd.DataFrame(rows).to_csv(output / "primary_association_rate_ratios.csv", index=False)


def write_model_results(predictions, output):
    groups = ["outcome", "validation", "model", "feature_set"]
    for name, extras in (("overall", []), ("by_year", [YEAR]), ("by_zone", ["coastal_zone"]),
                         ("by_county", [COUNTY])):
        records = []
        for key, block in predictions.groupby(groups + extras, dropna=False):
            records.append({**dict(zip(groups + extras, key)), **scores(block).to_dict()})
        pd.DataFrame(records).to_csv(output / f"metrics_{name}.csv", index=False)

    calibration = []
    for keys, block in predictions.groupby(groups):
        distinct = block["predicted"].nunique()
        bins = (pd.qcut(block["predicted"], min(10, distinct), labels=False, duplicates="drop")
                if distinct > 1 else pd.Series(0, index=block.index))
        for number, subset in block.assign(predicted_bin=bins).groupby("predicted_bin"):
            calibration.append({**dict(zip(groups, keys)), "bin": int(number) + 1, "n": len(subset),
                                "mean_predicted": subset["predicted"].mean(),
                                "mean_observed": subset["observed"].mean()})
    pd.DataFrame(calibration).to_csv(output / "calibration_by_predicted_bin.csv", index=False)

    increments = []
    for (endpoint, scenario, model), block in predictions.groupby(["outcome", "validation", "model"]):
        one = block.loc[block["feature_set"].eq("M1_environment")].set_index(KEYS).sort_index()
        two = block.loc[block["feature_set"].eq("M2_bloom")].set_index(KEYS).sort_index()
        if one.empty or two.empty:
            continue
        if not one.index.equals(two.index) or not one["observed"].equals(two["observed"]):
            raise RuntimeError("M1 and M2 were evaluated on different observations.")
        old = deviance_rows(one["observed"], one["predicted"]).mean()
        new = deviance_rows(two["observed"], two["predicted"]).mean()
        increments.append({"outcome": endpoint, "validation": scenario, "model": model, "n": len(one),
                           "m1_deviance": old, "m2_deviance": new, "deviance_m2_minus_m1": new - old,
                           "mae_m2_minus_m1": np.mean(np.abs(two["observed"] - two["predicted"]))
                                              - np.mean(np.abs(one["observed"] - one["predicted"]))})
    pd.DataFrame(increments).to_csv(output / "added_predictive_value.csv", index=False)
    if WRITE_ROW_OUTPUTS:
        predictions.to_csv(output / "test_predictions.csv", index=False)


def run_models(panel, eligible, endpoints, threads, output, county_holdout, stress):
    all_predictions, tuning, diagnostics, status = [], [], [], []
    for endpoint in endpoints:
        target, _ = OUTCOMES[endpoint]
        frame = panel.loc[eligible[endpoint]].copy()
        groups = model_features(frame)
        train, test = frame.loc[frame[YEAR].le(DEVELOPMENT_END)], frame.loc[frame[YEAR].gt(DEVELOPMENT_END)]
        try:
            if set(test[YEAR]) != set(range(DEVELOPMENT_END + 1, END + 1)) or test["time_index"].nunique() != 8:
                raise InsufficientData("The 2022–2023 holdout needs at least one eligible row in each of its eight quarters.")
            results, trials, notes = fit_scenario(train, test, target, groups, threads, "temporal_2022_2023",
                                                      output, endpoint, save=SAVE_XGBOOST_MODELS)
            all_predictions.append(results)
            tuning.extend(trials)
            diagnostics.extend(notes)
            status.append({"outcome": endpoint, "analysis": "temporal_2022_2023", "status": "ok"})
        except InsufficientData as exc:
            status.append({"outcome": endpoint, "analysis": "temporal_2022_2023", "status": str(exc)})
            continue
        if stress:
            try:
                results, trials, notes = fit_scenario(frame.loc[frame[YEAR].le(2019)],
                    frame.loc[frame[YEAR].ge(2020)], target, groups, threads, "stress_2020_2023",
                    output, endpoint, nb=False)
                all_predictions.append(results)
                tuning.extend(trials)
                status.append({"outcome": endpoint, "analysis": "stress_2020_2023", "status": "ok"})
            except InsufficientData as exc:
                status.append({"outcome": endpoint, "analysis": "stress_2020_2023", "status": str(exc)})
        if county_holdout:
            # County-specific tuning sees no rows from the held county or from 2022–2023.
            for county, block in test.groupby(COUNTY):
                label = f"county_{county}_2022_2023"
                try:
                    results, trials, notes = fit_scenario(train.loc[train[COUNTY].ne(county)], block,
                        target, groups, threads, label, output, endpoint, nb=False)
                    tuning.extend(trials)
                    all_predictions.append(results.assign(validation="county_holdout_2022_2023"))
                    status.append({"outcome": endpoint, "analysis": label, "status": "ok"})
                except InsufficientData as exc:
                    status.append({"outcome": endpoint, "analysis": label, "status": str(exc)})
        if endpoint == PRIMARY and RUN_ASSOCIATION:
            try:
                association_analysis(frame, target, output)
                status.append({"outcome": endpoint, "analysis": "association_2013_2023", "status": "ok"})
            except (InsufficientData, np.linalg.LinAlgError, FloatingPointError) as exc:
                status.append({"outcome": endpoint, "analysis": "association_2013_2023", "status": str(exc)})
    pd.DataFrame(status).to_csv(output / "analysis_status.csv", index=False)
    if not all_predictions:
        raise InsufficientData(f"No requested outcome could be fitted. See {output / 'analysis_status.csv'}.")
    write_model_results(pd.concat(all_predictions, ignore_index=True), output)
    if tuning:
        pd.concat(tuning, ignore_index=True).to_csv(output / "xgboost_tuning.csv", index=False)
    if diagnostics:
        pd.DataFrame(diagnostics).to_csv(output / "negative_binomial_diagnostics.csv", index=False)


def main(argv=None):
    from datetime import datetime
    from importlib.metadata import PackageNotFoundError, version

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=str(DATA_ROOT))
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--action", choices=("inventory", "audit", "fit"), default=ACTION)
    parser.add_argument("--input-mode", choices=("integrated", "separate"))
    parser.add_argument("--outcomes", nargs="+", choices=list(OUTCOMES), default=OUTCOMES_TO_FIT)
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    parser.add_argument("--county-holdout", action="store_true", default=RUN_COUNTY_HOLDOUT)
    parser.add_argument("--pandemic-stress", action="store_true", default=RUN_PANDEMIC_STRESS)
    args = parser.parse_args(argv)
    root = Path(args.data_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Data folder is not accessible: {root}")
    input_mode = args.input_mode or INPUT_MODE
    output = root / args.output_dir / f"{args.action}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    print(f"Run folder: {output}", flush=True)
    if args.action == "inventory":
        write_inventory(root, output, input_mode)
        return
    if args.threads <= 0:
        parser.error("--threads must be positive.")
    if BLOOM_LAG_QUARTERS not in {0, 1}:
        parser.error("BLOOM_LAG_QUARTERS must be 0 or 1.")
    panel, joins = build_panel(root, args.outcomes, input_mode)
    joins.to_csv(output / "source_join_audit.csv", index=False)
    eligible = audited_rows(panel, args.outcomes, output)
    if WRITE_ROW_OUTPUTS:
        panel = panel.assign(**{f"eligible_{name}": mask for name, mask in eligible.items()})
        panel.to_csv(output / "audited_zip_quarter_panel.csv", index=False)
    dependencies = {}
    for package in ("numpy", "scipy", "pandas", "scikit-learn", "xgboost", "xgboost-cpu", "statsmodels"):
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            continue
    settings = {"study_years": [START, END], "development_end": DEVELOPMENT_END, "action": args.action,
                "input_mode": input_mode, "denominator_screen": DENOMINATOR_SCREEN, "primary": PRIMARY,
                "features": model_features(panel), "association_adjust": ASSOCIATION_ADJUST,
                "min_bloom_paired_days": MIN_BLOOM_PAIRED_DAYS,
                "min_pollution_days": MIN_POLLUTION_DAYS, "bloom_lag_quarters": BLOOM_LAG_QUARTERS,
                "covariate_timing": "same-quarter retrospective", "cases": list(args.outcomes),
                "cohort_file": COHORT_FILE, "panel_file": PANEL_FILE if input_mode == "integrated" else None,
                "denominator_file": DENOMINATOR_FILE, "health_file": HEALTH_FILE if input_mode == "separate" else None,
                "verified_sparse_counts": VERIFIED_SPARSE_COUNTS, "seed": SEED, "threads": args.threads,
                "python": sys.version, "packages": dependencies}
    (output / "run_settings.json").write_text(json.dumps(settings, indent=2))
    if args.action == "fit":
        from threadpoolctl import threadpool_limits

        # XGBoost uses --threads; limiting BLAS separately avoids nested parallelism.
        with threadpool_limits(limits=1, user_api="blas"):
            run_models(panel, eligible, args.outcomes, args.threads, output, args.county_holdout, args.pandemic_stress)
    print(f"Finished. Results: {output}", flush=True)


if __name__ == "__main__":
    main()
