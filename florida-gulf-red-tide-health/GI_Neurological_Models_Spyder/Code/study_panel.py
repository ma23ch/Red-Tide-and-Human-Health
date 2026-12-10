"""Assemble outcome and exposure panels from the existing red tide project inputs."""

from functools import cached_property
from pathlib import Path
import re

import numpy as np
import pandas as pd

from red_tide_geography import (
    PACKAGED_DATA, PRISM_RELATIVE, STUDY_COHORT_FILENAME, STUDY_SOURCE_ZIP_COUNT,
    find_cohort, find_denominators, load_study_cohort,
)
from red_tide_health import (
    ALL_PATIENT_RELATIVE, EXTRACTION_RELATIVE, SELECTED_RELATIVE,
    read_aggregate_health, selected_count_path, write_health_source_audits,
)
from red_tide_paths import find_input
from red_tide_tables import (
    BLOOM, COUNTY, KEY, POP, TIME, Y, ZIP, daily_input, flag, join, numeric, require, table,
)
from red_tide_wind import WIND_DAY_FILE, describe_wind_input, read_preparation_receipt
from shoreline_inputs import COAST_DISTANCE, DISTANCES, band_folder, validate_shoreline_preparation

STUDY_COUNTIES = {
    "12005", "12015", "12017", "12021", "12029", "12033", "12037", "12045",
    "12053", "12057", "12065", "12081", "12087", "12091", "12101", "12103",
    "12113", "12115", "12123", "12129", "12131", "12071", "12075",
}
YEARS = (2013, 2023)
CLIMATE = ["temp_c", "precip_mm"]
OPTIONAL = (
    (Path("Demographic Data") / "Demographics_ZIP_Year.csv", [ZIP, "year"],
     ["pct_age65", "pct_female", "pct_hispanic", "pct_poverty"]),
    (Path("Ozone") / "Ozone_ZIP_Quarter.csv", KEY, ["ozone_ppb", "ozone_days"]),
    (Path("PM2.5") / "PM25_ZIP_Quarter.csv", KEY, ["pm25_ug_m3", "pm25_days"]),
    (Path("Sanitation Data") / "Sanitation_County_Quarter.csv", [COUNTY, *TIME], ["sanitation"]),
    (Path("Sanitation Data") / "Sanitation_ZIP_Static.csv", [ZIP], ["sanitation"]),
    (Path("Filtered Data") / "Viral_State_Quarter.csv", TIME, ["influenza_pct", "rsv_pct"]),
)
NUMERIC_FIELDS = list(dict.fromkeys([
    *CLIMATE, BLOOM, "bloom_sample_days", "bloom_paired_days", "bloom_onshore",
    "onshore_wind_ms", "wind_speed_ms", "wind_days",
    *[field for _, _, fields in OPTIONAL for field in fields],
]))


class StudyInputs:
    def __init__(self, data, denominator_screen="whole_zcta_11yr_candidate"):
        self.data = data
        self.prepared = data / "ML Models" / "Prepared Respiratory Inputs"
        self.health_folder = data / "FDOH Data" / "Final Redtide Related Diseases 1118"
        self.study_zips = data / "County" / "StudyCounties" / "StudyZips.csv"
        self.cohort_file = self.study_zips.with_name(STUDY_COHORT_FILENAME)
        self.denominator_screen = denominator_screen

    @cached_property
    def cohort(self):
        return load_study_cohort(
            self.cohort_file, self.study_zips, self.data, STUDY_SOURCE_ZIP_COUNT, STUDY_COUNTIES)

    @cached_property
    def cohort_path(self):
        return find_cohort(self.cohort_file, self.study_zips, self.data)

    @cached_property
    def selected_path(self):
        return selected_count_path(self.data / SELECTED_RELATIVE)

    @cached_property
    def all_patient_path(self):
        return find_input(self.data / ALL_PATIENT_RELATIVE)

    @cached_property
    def report_path(self):
        return find_input(self.health_folder / EXTRACTION_RELATIVE, required=False)

    @cached_property
    def health(self):
        return read_aggregate_health(self.all_patient_path, self.selected_path, self.report_path)

    @cached_property
    def denominator_path(self):
        primary = (self.data / "FDOH Data" / "Extracted Diseases 1123"
                   / "FDOH_Study_ZIP_Quarter_Denominators_2013_2023.xlsx")
        return find_denominators(primary, self.data, self.health_folder)

    @cached_property
    def denominators(self):
        frame = table(self.denominator_path, KEY, sheet="Quarterly denominators")
        require(frame, [POP, self.denominator_screen], self.denominator_path.name)
        numeric(frame, [POP])
        return frame

    @cached_property
    def distances(self):
        path = self.prepared / DISTANCES
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run the installer from the respiratory package.")
        validate_shoreline_preparation(self.data, self.prepared)
        frame = table(path, [ZIP])
        require(frame, [COAST_DISTANCE], path.name)
        return frame[[ZIP, COAST_DISTANCE]]

    @cached_property
    def preparation_status(self):
        _, rows = read_preparation_receipt(self.prepared)
        return {row["output"]: row["status"] for row in rows}

    @cached_property
    def wind_info(self):
        return describe_wind_input(self.data, self.prepared, self.prepared / WIND_DAY_FILE)

    @cached_property
    def wind(self):
        if not self.wind_info["usable"]:
            return None
        path = Path(self.wind_info["path"])
        wind = daily_input(path)
        if "onshore_wind_ms" not in wind:
            vectors = ["u10_ms", "v10_ms", "landward_east", "landward_north"]
            require(wind, vectors, path.name)
            numeric(wind, vectors)
            normal = np.hypot(wind.landward_east, wind.landward_north).dropna()
            if not np.isclose(normal, 1., atol=.02).all():
                raise ValueError("Landward direction must be a unit vector.")
            wind["onshore_wind_ms"] = wind.u10_ms * wind.landward_east + wind.v10_ms * wind.landward_north
            wind["wind_speed_ms"] = np.hypot(wind.u10_ms, wind.v10_ms)
        fields = [name for name in ("onshore_wind_ms", "wind_speed_ms") if name in wind]
        numeric(wind, fields)
        return wind[[*KEY, "date", *fields]]

    def environment_path(self, relative, centroid_linked=False):
        direct = self.data / relative
        prepared = self.prepared / relative.name
        if direct.is_file() and not centroid_linked:
            return direct
        if self.preparation_status.get(relative.name) == "prepared" and prepared.is_file():
            return prepared
        if relative == PRISM_RELATIVE:
            return find_input(direct, (PACKAGED_DATA / relative,))
        return None

    def outcome(self, disease, setting, out):
        health, quarters = self.health
        records = health.loc[health.setting.eq(setting)].copy()
        count_field = f"{disease.lower()}_records"
        count = records[count_field]
        matched = records.reconciliation_status.eq("match")
        positive_only = records.reconciliation_status.eq("reference_missing") & count.gt(0).fillna(False)
        # A reconciled quarter plus observed all-patient activity supports an implicit zero.
        eligible = records.all_patient_observed & (matched | positive_only)

        reporting_file = find_input(
            self.health_folder / "References" / f"{disease}_{setting}_selected_extract_Reporting.csv",
            required=False,
        )
        if reporting_file.is_file():
            reporting = table(reporting_file, KEY)
            require(reporting, ["reporting_complete"], reporting_file.name)
            flags = reporting.reporting_complete.map(lambda value: flag(value, "reporting_complete"))
            completed = reporting.loc[flags, KEY]
            if completed.empty:
                raise ValueError(f"{reporting_file.name} has no confirmed complete ZIP-quarters.")
            eligible &= pd.MultiIndex.from_frame(records[KEY]).isin(pd.MultiIndex.from_frame(completed))

        records[Y] = count.fillna(0).where(eligible).astype(float)
        records["eligible_source_reporting"] = eligible
        fields = ["all_patient_records", "all_patient_observed", "reconciliation_status",
                  "eligible_source_reporting", count_field, Y]
        records[[*KEY, *fields]].to_csv(out / "health_zip_quarter_audit.csv", index=False)
        # The shared ZIP totals audit checks all six selected count columns. Reuse its reconciliation
        # and keep the disease-specific ZIP-quarter audit above.
        write_health_source_audits(out, health, quarters, self.selected_path, write_zip_quarters=False)
        metadata = {
            "source": str(self.selected_path), "all_patient_source": str(self.all_patient_path),
            "quarterly_extraction_report": str(self.report_path) if self.report_path.is_file() else None,
            "reporting_file": str(reporting_file) if reporting_file.is_file() else None,
            "reporting_basis": "documented reporting" if reporting_file.is_file() else "observed source records",
            "count_basis": "selected extraction source records before encounter deduplication",
            "selected_count_column": f"{disease.lower()}_{setting.lower()}_records",
            "observed_all_patient_zip_quarters": int(records.all_patient_observed.sum()),
            "eligible_source_zip_quarters_before_other_screens": int(eligible.sum()),
            "setting_quarters": quarters.loc[quarters.setting.eq(setting),
                                            "reconciliation_status"].value_counts().to_dict(),
        }
        return records[[*KEY, *fields]], metadata

    def base_panel(self, band, out):
        review = self.cohort.merge(self.distances, on=ZIP, how="left", validate="one_to_one")
        numeric(review, [COAST_DISTANCE])
        review["shoreline_band_km"] = band
        review["inside_shoreline_band"] = review[COAST_DISTANCE].between(0, band)
        review.to_csv(out / "shoreline_cohort_audit.csv", index=False)
        if review[COAST_DISTANCE].isna().any() or review[COAST_DISTANCE].lt(0).any():
            raise ValueError("Every approved ZIP needs a valid distance. See shoreline_cohort_audit.csv.")
        cohort = review.loc[review.inside_shoreline_band, self.cohort.columns]
        if cohort.empty:
            raise ValueError(f"No ZIP population centroids within {band} km of the shoreline.")
        bounds = pd.MultiIndex.from_product([range(YEARS[0], YEARS[1]+1), range(1, 5)],
                                            names=TIME).to_frame(index=False)
        panel = cohort.merge(bounds, how="cross")
        den = self.denominators
        screen = self.denominator_screen
        overlap = "census_zcta_overlap_county_fips"
        review_fields = [name for name in (
            "acs_5yr_population", "zcta_boundary_vintage", "study_map_county_fips", overlap,
            "population_moe90_percent", "boundary_transition_change_at_least_20_percent_flag",
        ) if name in den]
        review = panel[[*KEY, COUNTY]].merge(den[[*KEY, POP, screen, *review_fields]], how="left",
                                            on=KEY, validate="one_to_one")
        review["denominator_usable"] = review[screen].map(lambda value: flag(value, screen)) & review[POP].gt(0)
        if overlap in review:
            review["county_overlaps_zcta"] = [
                county in re.findall(r"\b\d{5}\b", str(zcta)) if pd.notna(zcta) else pd.NA
                for county, zcta in zip(review[COUNTY], review[overlap])
            ]
        review.to_csv(out / "denominator_cohort_review.csv", index=False)
        if overlap in review and (review.denominator_usable & review.county_overlaps_zcta.eq(False)).any():
            raise ValueError("A usable ZIP has no land overlap with its assigned county. "
                             "See denominator_cohort_review.csv.")
        joins = []
        panel = join(panel, review.loc[review.denominator_usable, [*KEY, POP]],
                     KEY, str(self.denominator_path), joins)
        return panel, joins

    def daily_exposure(self, band):
        path = band_folder(self.prepared, band) / "Bloom_ZIP_Day.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run the installer from the respiratory package.")
        bloom = daily_input(path)
        require(bloom, ["shoreline_band_km", "bloom_cells_l"], path.name)
        numeric(bloom, ["shoreline_band_km", "bloom_cells_l"])
        if not bloom.shoreline_band_km.eq(band).all() or bloom.bloom_cells_l.lt(0).any():
            raise ValueError(f"{path.name} has an unexpected shoreline band or negative concentration.")
        bloom[BLOOM] = np.log1p(bloom.bloom_cells_l)
        sample = bloom.groupby(KEY, as_index=False).agg(
            bloom_log_cells=(BLOOM, "mean"), bloom_sample_days=(BLOOM, "count"))
        if self.wind is None:
            return sample, str(path)

        wind = self.wind
        paired = bloom.merge(wind[[ZIP, "date", "onshore_wind_ms"]], on=[ZIP, "date"],
                             how="left", validate="one_to_one")
        paired["bloom_onshore"] = paired[BLOOM] * paired.onshore_wind_ms.clip(lower=0)
        paired_quarter = paired.groupby(KEY, as_index=False).agg(
            bloom_onshore=("bloom_onshore", "mean"), bloom_paired_days=("bloom_onshore", "count"))
        wind_fields = {"onshore_wind_ms": ("onshore_wind_ms", "mean"),
                       "wind_days": ("onshore_wind_ms", "count")}
        if "wind_speed_ms" in wind:
            wind_fields["wind_speed_ms"] = ("wind_speed_ms", "mean")
        wind_quarter = wind.groupby(KEY, as_index=False).agg(**wind_fields)
        exposure = sample.merge(paired_quarter, on=KEY, validate="one_to_one")
        exposure = exposure.merge(wind_quarter, how="outer", on=KEY, validate="one_to_one")
        return exposure, f"{path} + {self.wind_info['path']}"

    def add_environment(self, panel, joins, exposure, label):
        panel = join(panel, exposure, KEY, label, joins)
        path = self.environment_path(PRISM_RELATIVE)
        prism = table(path, [COUNTY, *TIME])
        require(prism, CLIMATE, path.name)
        panel = join(panel, prism[[COUNTY, *TIME, *CLIMATE]], [COUNTY, *TIME], str(path), joins)
        for relative, keys, fields in OPTIONAL:
            zip_air = relative.name in {"Ozone_ZIP_Quarter.csv", "PM25_ZIP_Quarter.csv"}
            path = self.environment_path(relative, centroid_linked=zip_air)
            if path is None:
                continue
            right = table(path, keys)
            if zip_air and COUNTY in right:
                check = right[[ZIP, COUNTY]].drop_duplicates().merge(
                    panel[[ZIP, COUNTY]].drop_duplicates(), on=ZIP, suffixes=("_input", "_cohort"))
                if check[f"{COUNTY}_input"].ne(check[f"{COUNTY}_cohort"]).any():
                    raise ValueError(f"{path.name} has stale cohort county assignments. Rebuild it.")
            use = [col for col in fields if col in right and col not in panel]
            if use:
                panel = join(panel, right[[*keys, *use]], keys, str(path), joins)

        numeric(panel, [col for col in NUMERIC_FIELDS if col in panel])
        for col in (BLOOM, "bloom_onshore", "precip_mm", "wind_speed_ms"):
            if col in panel and panel[col].lt(0).any():
                raise ValueError(f"{col} must be nonnegative.")
        periods = pd.PeriodIndex.from_fields(year=panel.year, quarter=panel.quarter, freq="Q")
        days = (periods.end_time.normalize() - periods.start_time).days + 1
        for col in ("bloom_sample_days", "bloom_paired_days", "wind_days", "ozone_days", "pm25_days"):
            if col in panel and (panel[col].lt(0) | panel[col].gt(days) | panel[col].fillna(0).mod(1).ne(0)).any():
                raise ValueError(f"Invalid quarterly day count in {col}.")
        if "bloom_paired_days" in panel and panel.bloom_paired_days.gt(panel.bloom_sample_days).any():
            raise ValueError("Paired bloom–wind days exceed sampled bloom days.")
        return panel


def eligible_panel(panel, model, min_bloom_days, adjusters, out):
    panel = panel.sort_values(KEY).reset_index(drop=True)
    panel["time"] = (panel.year - YEARS[0]) * 4 + panel.quarter - 1
    panel["pandemic"] = panel.year.between(2020, 2021).astype(int)
    valid_bloom = panel[BLOOM].notna() & panel.bloom_sample_days.ge(min_bloom_days)
    panel["lag0"] = panel[BLOOM].where(valid_bloom)
    panel["lag1"] = panel.groupby(ZIP, sort=False).lag0.shift()
    valid_lags = panel[["lag0", "lag1"]].notna().all(axis=1)
    if model == "DLNM":
        require(panel, CLIMATE + list(adjusters), "DLNM covariates")
        exposure_ok = valid_lags
        covariates_ok = panel[CLIMATE + list(adjusters)].notna().all(axis=1)
    else:
        required = ["bloom_onshore", "onshore_wind_ms", "bloom_paired_days"]
        require(panel, required, "Prepared XGBoost bloom and wind inputs")
        exposure_ok = (valid_bloom & panel.bloom_paired_days.ge(min_bloom_days)
                       & panel[["bloom_onshore", "onshore_wind_ms"]].notna().all(axis=1))
        covariates_ok = pd.Series(True, index=panel.index)
    eligible = panel[Y].notna() & panel[POP].notna() & exposure_ok & covariates_ok
    audit = {
        "grid_rows": 1, "reporting_ok": panel.eligible_source_reporting.eq(True),
        "denominators_ok": panel[POP].notna(), "exposure_ok": exposure_ok,
        "covariates_ok": covariates_ok, "all_patient_observed": panel.all_patient_observed.eq(True),
        "reconciled_source_quarter": panel.reconciliation_status.eq("match"),
        "observed_zero": panel[Y].eq(0), "unknown_count": panel[Y].isna(), "eligible": eligible,
    }
    (panel.assign(**audit).groupby(TIME)[list(audit)].sum().to_csv(out / "quarter_coverage.csv"))
    available = [name for name in NUMERIC_FIELDS if name in panel]
    panel.groupby("year")[available].count().to_csv(out / "covariate_nonmissing_by_year.csv")
    reference = panel.loc[valid_lags & panel[POP].notna(), ["lag0", "lag1"]].to_numpy().ravel()
    return panel.loc[eligible].copy(), reference
