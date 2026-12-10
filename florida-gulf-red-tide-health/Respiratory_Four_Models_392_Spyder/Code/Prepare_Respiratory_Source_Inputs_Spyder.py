"""Inspect and prepare the 2013–2023 respiratory-model source tables in Spyder."""

from contextlib import contextmanager, closing
import csv
from datetime import datetime, timezone
from hashlib import sha256
from importlib import import_module
import io
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

from respiratory_file_paths import WIND_DIRECTIONS_FILE, ZIP_GEOGRAPHY_FOLDER, find_input, geography_inventory
from respiratory_health_counts import (
    ALL_PATIENT_RELATIVE, SELECTED_RELATIVE, EXTRACTION_RELATIVE,
    read_aggregate_health, selected_count_path, write_health_source_audits,
)
from respiratory_study_inputs import (
    DISEASE_CODE_WORKBOOK, RESPIRATORY_WORKBOOKS, STUDY_COHORT_FILENAME,
    STUDY_SOURCE_ZIP_COUNT, find_cohort, find_denominators,
    find_disease_code_workbook, find_health_workbook, find_study_zips,
    load_study_cohort, study_zip_review,
)
from Install_Prepared_Respiratory_Inputs_Spyder import install_inputs
from respiratory_wind_inputs import (
    PREPARATION_STATUS_FILE, WIND_COVERAGE_FILE, WIND_DAY_FILE, WIND_INSTALL,
    describe_wind_input, read_preparation_receipt,
)
from shoreline_exposure import (
    BANDS_KM, COAST_DISTANCE, DISTANCES, JOIN_DISTANCE_KM, SHORELINE_FILE,
    run_shoreline_preparation, validate_shoreline_preparation,
)

DATA = Path(os.environ.get("RED_TIDE_DATA_ROOT",
    (Path.home() / "Red Tide" / "Data")))
OUTPUT = DATA / "ML Models" / "Prepared Respiratory Inputs"
ACTION = "install"  # Options: "install", "prepare", "inventory", "wind", "shoreline", "centroids".
HEALTH = DATA / "FDOH Data" / "Final Redtide Related Diseases 1118"
ALL_PATIENT_COUNTS = DATA / ALL_PATIENT_RELATIVE
SELECTED_RECORD_COUNTS = DATA / SELECTED_RELATIVE
QUARTERLY_EXTRACTION_REPORT = HEALTH / EXTRACTION_RELATIVE
PRISM_FOLDER = DATA / "Pecipitation and Temp"
BLOOM_SOURCE = DATA / "Red Tide Bloom Data" / "Florida_K_brevis" / "Florida_K_brevis_Samples.gpkg"
WIND_FOLDER = DATA / "Wind Data"
STUDY_ZIPS = DATA / "County" / "StudyCounties" / "StudyZips.csv"
COHORT_FILE = STUDY_ZIPS.parent / STUDY_COHORT_FILENAME
EXTRACTED_DISEASES = DATA / "FDOH Data" / "Extracted Diseases 1123"
DENOMINATORS = EXTRACTED_DISEASES / "FDOH_Study_ZIP_Quarter_Denominators_2013_2023.xlsx"
DISEASE_WORKBOOK = EXTRACTED_DISEASES / DISEASE_CODE_WORKBOOK
GEOGRAPHY = DATA / ZIP_GEOGRAPHY_FOLDER
CENTROIDS = GEOGRAPHY / "ZIP_Population_Centroids.csv"
CENTROID_COVERAGE = GEOGRAPHY / "ZIP_Centroid_Coverage.csv"
SHORE_REVIEW = GEOGRAPHY / "ZIP_Shore_Directions_Review.csv"
SHORE_DIRECTIONS = GEOGRAPHY / WIND_DIRECTIONS_FILE
POPULATION_BLOCKS = GEOGRAPHY / "Census_Blocks_for_ZIP_Centroids.csv"
SHORELINE = Path(__file__).resolve().with_name(SHORELINE_FILE)
USE_SHORELINE_BANDS = True
# Optional legacy mode only.
BLOOM_RADIUS_KM = 10.0
MIN_AQS_OBS_PERCENT = 75
# Keep the measured mean and coverage separately. Apply any sampling-day rule in sensitivity analyses.
MIN_AQS_DAYS = 1
# Nearby stations may serve as a proxy for missing county-quarters.
USE_NEARBY_AQS = True
NEARBY_AQS_MAX_KM = 50.0
MIN_NEARBY_AQS_DAYS = 23
# Optional CSVs with the same headers as the selected project exports.
REGIONAL_OZONE_CSV = None
REGIONAL_PM25_CSV = None
GULF_LAYER = "kb_samples_2013_2023"
ZIP = "residence_zip"
COUNTY = "county_fips"
TIME = ["year", "quarter"]
WINDOW = ("2013-01-01", "2023-12-31")
COUNTIES = {
    "Bay": "12005", "Charlotte": "12015", "Citrus": "12017", "Collier": "12021",
    "Dixie": "12029", "Escambia": "12033", "Franklin": "12037", "Gulf": "12045",
    "Hernando": "12053", "Hillsborough": "12057", "Jefferson": "12065", "Lee": "12071",
    "Levy": "12075", "Manatee": "12081", "Monroe": "12087", "Okaloosa": "12091",
    "Pasco": "12101", "Pinellas": "12103", "Santa Rosa": "12113", "Sarasota": "12115",
    "Taylor": "12123", "Wakulla": "12129", "Walton": "12131",
}
OZONE_NAME = "EPA_AQS_Ozone_MDA8_Monitor_Day_2013_2023.csv"
PM_NAME = "FDOH_Study_County_AQS_88101_Daily_2013_2023.csv"
WIND_SUFFIXES = {".nc", ".nc4", ".netcdf", ".grib", ".grb", ".grib2", ".grb2"}


def require(frame, fields, label):
    missing = sorted(set(fields) - set(frame))
    if missing:
        raise ValueError(f"{label} is missing {missing}.")


def study_days(frame, date_col="date"):
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame[date_col], format="mixed", errors="raise").dt.normalize()
    if frame.date.isna().any():
        raise ValueError(f"Missing date in {date_col}.")
    return frame.loc[frame.date.between(*WINDOW)].copy()


def quarterly(frame):
    return frame.assign(year=frame.date.dt.year, quarter=frame.date.dt.quarter)


def county_grid():
    return pd.MultiIndex.from_product(
        [sorted(COUNTIES.values()), range(2013, 2024), range(1, 5)],
        names=[COUNTY, *TIME]).to_frame(index=False)


def numeric(col, label):
    result = pd.to_numeric(col, errors="raise")
    if np.isinf(result).any():
        raise ValueError(f"Nonfinite values in {label}.")
    return result


def save_table(frame, name):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".source_stage_", dir=OUTPUT) as work:
        stage = Path(work) / name
        frame.to_csv(stage, index=False)
        stage.replace(OUTPUT / name)


def county_for_prism(path):
    suffix = re.sub(r"\s*\(\d+\)$", "", path.stem.rsplit(",", 1)[-1].strip())
    suffix = re.sub(r"\s+county$", "", suffix, flags=re.I)
    return next((fips for name, fips in COUNTIES.items() if name.casefold() == suffix.casefold()), None)


def read_prism(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        date_line = next((i for i, row in enumerate(reader) if row and row[0].strip() == "Date"), None)
    if date_line is None:
        raise ValueError(f"Date header not found in {path.name}.")
    data = pd.read_csv(path, skiprows=date_line, encoding="utf-8-sig", na_values=[-9999])
    data.columns = data.columns.str.strip()
    fields = {"ppt (mm)": "daily_precip_mm", "tmean (degrees C)": "daily_temp_c"}
    require(data, ["Date", *fields], path.name)
    data = study_days(data.rename(columns=fields), "Date")
    if data.date.duplicated().any():
        raise ValueError(f"{path.name} has duplicate dates.")
    for field in fields.values():
        data[field] = numeric(data[field], field)
    if data.daily_precip_mm.lt(0).any():
        raise ValueError(f"Negative precipitation in {path.name}.")
    return data[["date", *fields.values()]].assign(county_fips=county_for_prism(path))


def prepare_prism(folder):
    paths = [p for p in sorted(folder.glob("*.csv")) if county_for_prism(p)]
    if not paths:
        raise FileNotFoundError(f"No county-name PRISM CSV files found in {folder}.")
    codes = [county_for_prism(p) for p in paths]
    if len(codes) != len(set(codes)):
        raise ValueError("More than one PRISM reference series was found for a county.")
    daily = quarterly(pd.concat([read_prism(p) for p in paths], ignore_index=True))
    reduced = daily.groupby([COUNTY, *TIME], as_index=False).agg(
        temp_c=("daily_temp_c", "mean"), precip_mm=("daily_precip_mm", "sum"),
        prism_temp_days=("daily_temp_c", "count"), prism_precip_days=("daily_precip_mm", "count"))
    report = county_grid().merge(reduced, how="left", validate="one_to_one")
    periods = pd.PeriodIndex.from_fields(year=report.year, quarter=report.quarter, freq="Q")
    report["days_in_quarter"] = (periods.end_time.normalize() - periods.start_time).days + 1
    for value, day_count in [("temp_c", "prism_temp_days"), ("precip_mm", "prism_precip_days")]:
        report[day_count] = report[day_count].fillna(0).astype(int)
        report[value] = report[value].where(report[day_count].eq(report.days_in_quarter))
    names = {code: name for name, code in COUNTIES.items()}
    report["county_name"] = report[COUNTY].map(names)
    return report


@contextmanager
def named_csv(folder, name):
    direct = folder / name
    if direct.is_file():
        with direct.open(encoding="utf-8-sig", newline="") as handle:
            yield handle
        return
    matches = []
    for path in sorted(folder.glob("*.zip")):
        with ZipFile(path) as archive:
            matches.extend((path, n) for n in archive.namelist() if Path(n).name == name)
    if not matches:
        raise FileNotFoundError(f"{name} was not found in {folder} or its ZIP archives.")
    if len(matches) > 1:
        raise ValueError(f"Multiple archive copies of {name} in {folder}. Use the intended file.")
    path, member = matches[0]
    with ZipFile(path) as archive, archive.open(member) as raw:
        with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as handle:
            yield handle


def prepare_aqs(folder, pollutant, references=None, regional_csv=None):
    ozone = pollutant == "ozone"
    name = OZONE_NAME if ozone else PM_NAME
    with named_csv(folder, name) as stream:
        frame = pd.read_csv(stream, dtype=str)
    value_col = "Ozone MDA8 ppb" if ozone else "Arithmetic Mean"
    fields = ["Date Local", "AQS Site ID", value_col, "Observation Count", "Observation Percent",
              "Latitude", "Longitude"]
    fields += (["County FIPS"] if ozone else ["State Code", "County Code",
        "Parameter Code", "Sample Duration", "Units of Measure"])
    require(frame, fields, name)
    if regional_csv is not None:
        regional = pd.read_csv(regional_csv, dtype=str)
        require(regional, fields, str(regional_csv))
        frame = pd.concat([frame, regional], ignore_index=True)
    frame = frame[fields].apply(lambda col: col.str.strip())
    frame["value"] = numeric(frame[value_col], value_col)
    frame = frame.loc[frame.value.notna()
                      & numeric(frame["Observation Count"], "Observation Count").gt(0)
                      & numeric(frame["Observation Percent"], "Observation Percent").ge(MIN_AQS_OBS_PERCENT)].copy()
    if ozone:
        frame[COUNTY] = frame["County FIPS"].str.zfill(5)
    else:
        frame[COUNTY] = frame["State Code"].str.zfill(2) + frame["County Code"].str.zfill(3)
        frame = frame.loc[frame["Parameter Code"].eq("88101")].copy()
        frame["priority"] = frame["Sample Duration"].str.upper().map({"24 HOUR": 1, "24-HR BLK AVG": 2})
        frame = frame.loc[frame.priority.notna()].copy()
        if not frame["Units of Measure"].str.casefold().eq("micrograms/cubic meter (lc)").all():
            raise ValueError("Review unexpected units in the selected PM2.5 files.")
    frame = study_days(frame, "Date Local")
    station = [COUNTY, "AQS Site ID", "date"]
    if not frame[COUNTY].str.fullmatch(r"\d{5}").fillna(False).all() or frame["AQS Site ID"].isna().any():
        raise ValueError(f"Missing or invalid AQS site or county ID in {name}.")
    if not ozone:
        frame = frame.loc[frame.priority.eq(frame.groupby(station).priority.transform("min"))].copy()
    # Collapse replicated summaries or instruments at each site before averaging sites.
    sites = frame.drop_duplicates([*station, "value"]).groupby(station).value.median()
    if references is not None and not references.empty:
        return aqs_zip_assignments(references, frame, sites, pollutant)
    daily = quarterly(sites.groupby([COUNTY, "date"]).mean().rename("value").reset_index())
    value_name = "ozone_ppb" if ozone else "pm25_ug_m3"
    days_name = "ozone_days" if ozone else "pm25_days"
    sites_name = "ozone_sites" if ozone else "pm25_sites"
    report = daily.groupby([COUNTY, *TIME], as_index=False).agg(
        **{value_name: ("value", "mean"), days_name: ("value", "count")})
    active_sites = quarterly(sites.reset_index()).groupby([COUNTY, *TIME])["AQS Site ID"].nunique()
    report = report.merge(active_sites.rename(sites_name).reset_index(),
                          on=[COUNTY, *TIME], validate="one_to_one")
    report = county_grid().merge(report, how="left", validate="one_to_one")
    report[[days_name, sites_name]] = report[[days_name, sites_name]].fillna(0).astype(int)
    report[value_name] = report[value_name].where(report[days_name].ge(MIN_AQS_DAYS))
    prefix = "ozone" if ozone else "pm25"
    report[f"{prefix}_local_value"] = report[value_name]
    report[f"{prefix}_local_days"] = report[days_name]
    report[f"{prefix}_local_sites"] = report[sites_name]
    report[f"{prefix}_source"] = np.where(report[value_name].notna(), "in_county", "missing")
    return report


def aqs_zip_assignments(references, frame, sites, pollutant):
    prefix = "ozone" if pollutant == "ozone" else "pm25"
    value_name = "ozone_ppb" if pollutant == "ozone" else "pm25_ug_m3"
    days_name = f"{prefix}_days"
    ids = [COUNTY, "AQS Site ID"]
    locations = quarterly(frame[[*ids, "date", "Latitude", "Longitude"]].copy())
    for field in ("Latitude", "Longitude"):
        locations[field] = numeric(locations[field], field)
    location = locations.groupby([*ids, *TIME])[["Latitude", "Longitude"]].median()
    donors = (quarterly(sites.reset_index()).groupby([*ids, *TIME]).value
              .agg(["mean", "count"]).join(location).reset_index())
    donors = donors.loc[donors.Latitude.between(23, 32) & donors.Longitude.between(-91, -77)]
    bounds = county_grid()[TIME].drop_duplicates()
    grid = references[[ZIP, COUNTY, "latitude", "longitude"]].merge(bounds, how="cross")
    candidates = grid.merge(donors, on=TIME, suffixes=("", "_donor"))
    candidates["is_local"] = candidates[COUNTY].eq(candidates[f"{COUNTY}_donor"])
    local = candidates.is_local & candidates["count"].ge(MIN_AQS_DAYS)
    nearby = USE_NEARBY_AQS & ~candidates.is_local & candidates["count"].ge(MIN_NEARBY_AQS_DAYS)
    candidates = candidates.loc[local | nearby].copy()
    a = sphere(candidates.latitude, candidates.longitude)
    b = sphere(candidates.Latitude, candidates.Longitude)
    candidates["distance_km"] = 2 * 6371.0088 * np.arcsin(np.clip(np.linalg.norm(a - b, axis=1) / 2, 0, 1))
    candidates = candidates.loc[candidates.distance_km.le(NEARBY_AQS_MAX_KM)]
    nearest = (candidates.sort_values(["is_local", "distance_km", "count", "AQS Site ID"],
                                      ascending=[False, True, False, True])
               .drop_duplicates([ZIP, *TIME]).copy())
    nearest[f"{prefix}_source"] = np.where(nearest.is_local, "in_county", "nearby_station")
    renames = {"mean": value_name, "count": days_name, "distance_km": f"{prefix}_station_distance_km",
               "AQS Site ID": f"{prefix}_station_id", f"{COUNTY}_donor": f"{prefix}_station_county_fips"}
    nearest = nearest[[ZIP, *TIME, f"{prefix}_source", *renames]].rename(columns=renames)
    report = grid.merge(nearest, on=[ZIP, *TIME], how="left", validate="one_to_one")
    report[f"{prefix}_source"] = report[f"{prefix}_source"].fillna("missing")
    report[days_name] = report[days_name].fillna(0).astype(int)
    return report

def read_points(path, source=None):
    points = pd.read_csv(path if source is None else io.BytesIO(source), dtype={ZIP: str})
    require(points, [ZIP, "latitude", "longitude"], path.name)
    if not points[ZIP].str.fullmatch(r"(?!00)\d{5}").fillna(False).all() or points[ZIP].duplicated().any():
        raise ValueError("Use one population centroid per residence ZIP.")
    for value, low, high in [("latitude", 24, 31), ("longitude", -89.25, -79.5)]:
        points[value] = numeric(points[value], value)
        if not points[value].between(low, high).all():
            raise ValueError(f"{value} outside the requested ERA5 area.")
    return points


def read_gulf(source):
    source = find_input(source)
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        meta = db.execute(
            "SELECT srs_id FROM gpkg_geometry_columns WHERE table_name=?", (GULF_LAYER,)).fetchone()
        if meta != (4326,):
            raise ValueError(f"Use the Gulf-screened layer {GULF_LAYER} with WGS 84 coordinates.")
        frame = pd.read_sql_query(
            f'SELECT sample_date, latitude, longitude, cells_l FROM "{GULF_LAYER}"', db)
    frame = study_days(frame, "sample_date")
    for value in ("latitude", "longitude", "cells_l"):
        frame[value] = numeric(frame[value], value)
    if frame.cells_l.lt(0).any() or not (
        frame.latitude.between(-90, 90) & frame.longitude.between(-180, 180)
    ).all():
        raise ValueError("Invalid Gulf sample coordinates or cell counts.")
    return frame.dropna(subset=["cells_l"])


def sphere(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def prepare_bloom(source, points, radius_km):
    from scipy.spatial import cKDTree

    if radius_km not in BANDS_KM:
        raise ValueError(f"Choose a centroid radius from {BANDS_KM} km.")
    samples = read_gulf(source)
    tree = cKDTree(sphere(samples.latitude, samples.longitude))
    chord = 2 * np.sin(radius_km / (2 * 6371.0088))
    matches = tree.query_ball_point(sphere(points.latitude, points.longitude), r=chord)
    frames = [samples.iloc[indices][["date", "cells_l"]].assign(residence_zip=zip_code)
              for zip_code, indices in zip(points[ZIP], matches) if len(indices)]
    if not frames:
        raise ValueError("No samples are within the configured radius of the shoreline points.")
    daily = pd.concat(frames, ignore_index=True).groupby([ZIP, "date"], as_index=False).agg(
        bloom_cells_l=("cells_l", "mean"), bloom_samples=("cells_l", "count"))
    return daily.assign(bloom_radius_km=radius_km)


def wind_members(folder):
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in WIND_SUFFIXES:
            yield path, None
        elif path.suffix.lower() == ".zip":
            with ZipFile(path) as archive:
                members = [f.filename for f in archive.infolist()
                           if not f.is_dir() and Path(f.filename).suffix.lower() in WIND_SUFFIXES]
            for member in members:
                yield path, member


@contextmanager
def wind_file(path, member):
    if member is None:
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="era5_wind_") as work:
        extracted = Path(work) / ("wind" + Path(member).suffix.lower())
        with ZipFile(path) as archive, archive.open(member) as source, extracted.open("wb") as target:
            shutil.copyfileobj(source, target)
        yield extracted


def wind_grid_indices(grid, points, label):
    if grid.ndim != 1 or not np.isfinite(grid).all() or len(set(grid)) != len(grid):
        raise ValueError(f"Expected distinct 1D ERA5 {label} values.")
    if not np.logical_and(points >= min(grid) - 1e-6, points <= max(grid) + 1e-6).all():
        raise ValueError(f"Some ZIP population centroids fall outside the ERA5 {label} grid.")
    return np.abs(grid[:, None] - points).argmin(axis=0)


def open_wind(path, points):
    import xarray as xr

    is_grib = path.suffix.lower() in {".grib", ".grb", ".grib2", ".grb2"}
    options = {"engine": "cfgrib", "backend_kwargs": {"indexpath": ""}} if is_grib else {}
    with xr.open_dataset(path, **options) as ds:
        variables = []
        for names in (("u10", "10m_u_component_of_wind"), ("v10", "10m_v_component_of_wind")):
            hit = next((name for name in names if name in ds.data_vars), None)
            if hit is None:
                raise ValueError("Each ERA5 member must contain both 10 m u and v winds.")
            variables.append(hit)
        time = next((name for name in ("valid_time", "time")
                     if name in ds.coords and ds[name].ndim == 1), None)
        if time is None or not {"latitude", "longitude"}.issubset(ds.coords):
            raise ValueError("Expected 1D ERA5 latitude, longitude, and hourly UTC time.")
        time_dim = ds[time].dims[0]
        utc = pd.DatetimeIndex(pd.to_datetime(ds[time].values, utc=True))
        if utc.hasnans or not (utc == utc.floor("h")).all():
            raise ValueError("ERA5 timestamps must be populated and aligned to the hour.")
        lat = np.asarray(ds.latitude.values)
        lon = ((np.asarray(ds.longitude.values) + 180) % 360) - 180
        j = wind_grid_indices(lat, points.latitude.to_numpy(), "latitude")
        i = wind_grid_indices(lon, points.longitude.to_numpy(), "longitude")
        grid = np.column_stack([lat[j], lon[i]])
        data = []
        for name in variables:
            var = ds[name]
            units = str(var.attrs.get("units", "")).replace(" ", "").replace("**", "^")
            if units not in {"ms-1", "ms^-1", "m/s"}:
                raise ValueError(f"Unexpected ERA5 wind units for {name}: {var.attrs.get('units')!r}.")
            dims = (time_dim, "latitude", "longitude")
            extra = {d: 0 for d in var.dims if d not in dims and var.sizes[d] == 1}
            var = var.isel(extra, drop=True)
            if set(var.dims) != set(dims):
                raise ValueError(f"Unexpected ERA5 dimensions for {name}: {var.dims}.")
            sampled = var.isel(latitude=xr.DataArray(j, dims="site"),
                               longitude=xr.DataArray(i, dims="site"))
            data.append(sampled.transpose(time_dim, "site").load().values.astype(np.float32))
    if any(np.isinf(component).any() for component in data):
        raise ValueError("Nonfinite wind values.")
    return utc, data, grid


def prepare_wind(folder, points):
    from zoneinfo import ZoneInfo

    fields = ["landward_east", "landward_north", "timezone"]
    require(points, fields, "Landward directions for ZIP-associated shoreline")
    east, north = (numeric(points[f], f).to_numpy(dtype=float) for f in fields[:2])
    if not np.isclose(np.hypot(east, north), 1, atol=.02).all():
        raise ValueError("Each landward wind direction must be a unit vector.")
    if not points.timezone.isin({"America/New_York", "America/Chicago"}).all():
        raise ValueError("Supply the verified Eastern or Central timezone for each ZIP point.")
    files = list(wind_members(folder))
    if not files:
        raise FileNotFoundError(f"No ERA5 NetCDF or GRIB members in {folder}.")
    times, eastward, northward = [], [], []
    base_grid = None
    for path, member in files:
        print("Reading ERA5 wind", path.name, member or "", flush=True)
        with wind_file(path, member) as extracted:
            utc, (u, v), grid = open_wind(extracted, points)
        if base_grid is None:
            base_grid = grid
        if not np.allclose(base_grid, grid, atol=1e-6, rtol=0):
            raise ValueError("ERA5 grid selection differs between source files.")
        times.append(utc)
        eastward.append(u)
        northward.append(v)
    utc = times[0].append(times[1:])
    order = utc.argsort(kind="stable")
    utc = utc[order]
    eastward = np.concatenate(eastward)[order]
    northward = np.concatenate(northward)[order]
    repeats = np.flatnonzero(utc.duplicated())
    if repeats.size and any(
        not np.allclose(values[repeats], values[repeats - 1], equal_nan=True, rtol=0, atol=1e-6)
        for values in (eastward, northward)
    ):
        raise ValueError("Overlapping ERA5 timestamps disagree at sampled cells.")
    keep = ~utc.duplicated()
    utc, u, v = utc[keep], eastward[keep], northward[keep]
    del eastward, northward
    out = []
    for zone, rows in points.groupby("timezone", sort=False):
        timezone = ZoneInfo(zone)
        dates = utc.tz_convert(timezone).tz_localize(None).normalize()
        dates_in_period = pd.date_range(*WINDOW, freq="D")
        starts = pd.date_range(dates_in_period[0], dates_in_period[-1] + pd.Timedelta(days=1),
                               freq="D").tz_localize(timezone)
        hours_expected = pd.Series(np.diff(starts.asi8) // 3_600_000_000_000, index=dates_in_period)
        index = rows.index.to_numpy()
        u_zone, v_zone = u[:, index], v[:, index]
        along = u_zone * east[index].astype(np.float32) + v_zone * north[index].astype(np.float32)
        by_zone = {}
        for values, label in [(along, "onshore_wind_ms"), (np.hypot(u_zone, v_zone), "wind_speed_ms")]:
            grouped = pd.DataFrame(values, index=dates, columns=rows[ZIP]).groupby(level=0)
            means = grouped.mean().reindex(dates_in_period)
            count = grouped.count().reindex(dates_in_period, fill_value=0)
            means = means.where(count.eq(hours_expected, axis=0))
            means.index.name = "date"
            by_zone[label] = means.stack(future_stack=True)
            if label == "onshore_wind_ms":
                count.index.name = "date"
                by_zone["wind_hours"] = count.stack(future_stack=True)
        out.append(pd.DataFrame(by_zone).reset_index())
    return pd.concat(out, ignore_index=True).sort_values([ZIP, "date"]).reset_index(drop=True)


def header_files(folder, stem, suffixes):
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in suffixes
                  and re.sub(r"\s*\(\d+\)$", "", p.stem).casefold() == stem.casefold())


def approved_cohort():
    return load_study_cohort(COHORT_FILE, STUDY_ZIPS, DATA, STUDY_SOURCE_ZIP_COUNT, COUNTIES.values())


def approved_points():
    cohort = approved_cohort()
    points = read_points(find_input(CENTROIDS))
    points = cohort.merge(points.drop(columns=[COUNTY], errors="ignore"),
                          on=ZIP, how="left", validate="one_to_one")
    if points[["latitude", "longitude"]].isna().any(axis=None):
        raise ValueError("Provide a population centroid for every approved ZIP.")
    return points.reset_index(drop=True)


def wind_points():
    directions_path = find_input(SHORE_DIRECTIONS, required=False)
    if not directions_path.is_file():
        raise FileNotFoundError(f"Wind directions are missing: {directions_path}. Complete {SHORE_REVIEW.name} "
                                "and run Build_ZIP_Shore_Directions_Spyder.py.")
    source = directions_path.read_bytes()
    directions = pd.read_csv(io.BytesIO(source), dtype={ZIP: str}, encoding="utf-8-sig")
    fields = [ZIP, "landward_east", "landward_north", "timezone"]
    require(directions, fields, directions_path.name)
    if not directions[ZIP].str.fullmatch(r"(?!00)\d{5}").fillna(False).all() or directions[ZIP].duplicated().any():
        raise ValueError(f"{directions_path.name} needs one row per valid residence ZIP.")
    optional = [name for name in ("review_priority", "shoreline_reference") if name in directions]
    centroid_fields = ["latitude", "longitude"]
    centroid_path = find_input(CENTROIDS)
    centroid_bytes = centroid_path.read_bytes()
    centroids = read_points(centroid_path, source=centroid_bytes)
    points = directions[fields + optional].merge(
        centroids[[ZIP, *centroid_fields]], on=ZIP, how="left", validate="one_to_one")
    missing = points.loc[points[centroid_fields].isna().any(axis=1), ZIP]
    if not missing.empty:
        example = ", ".join(missing.head(10))
        raise ValueError(f"Population centroids are missing for {len(missing)} wind direction ZIPs, including {example}.")

    metadata = dict(shore_directions_source=str(directions_path.resolve()),
                    shore_directions_sha256=sha256(source).hexdigest(),
                    centroid_source=str(centroid_path.resolve()),
                    centroid_sha256=sha256(centroid_bytes).hexdigest(),
                    wind_zip_scope="directions_with_population_centroids")
    if USE_SHORELINE_BANDS:
        local = find_input(OUTPUT / DISTANCES, required=False)
        bundled = (Path(__file__).resolve().parents[1] / "Prepared_Data" / "ML Models"
                   / "Prepared Respiratory Inputs" / DISTANCES)
        distance_path = find_input(local, (bundled,), required=False)
        if not distance_path.is_file():
            raise FileNotFoundError(f"Shoreline distances are missing: {local}. "
                                    'Copy the prepared tables or run with ACTION = "shoreline".')
        distances = pd.read_csv(distance_path, dtype={ZIP: str})
        require(distances, [ZIP, COAST_DISTANCE], distance_path.name)
        distance_fields = [ZIP, COAST_DISTANCE]
        if distance_path.parent == OUTPUT:
            validate_shoreline_preparation(DATA, OUTPUT)
        else:
            require(distances, centroid_fields, distance_path.name)
        if set(centroid_fields).issubset(distances.columns):
            distance_fields.extend(centroid_fields)
        points = points.merge(distances[distance_fields], on=ZIP, how="left", validate="one_to_one",
                              suffixes=("", "_distance"))
        points[COAST_DISTANCE] = numeric(points[COAST_DISTANCE], COAST_DISTANCE)
        if (points[COAST_DISTANCE].isna() | points[COAST_DISTANCE].lt(0)).any():
            raise ValueError(f"Prepare valid shoreline distances for all ZIPs in {directions_path.name}.")
        if set(centroid_fields).issubset(distance_fields):
            recorded = points[[name + "_distance" for name in centroid_fields]].to_numpy(dtype=float)
            if not np.allclose(recorded, points[centroid_fields].to_numpy(), rtol=0, atol=1e-6):
                raise ValueError('Shoreline distances use different population centroids. Run ACTION = "shoreline".')
            points = points.drop(columns=[name + "_distance" for name in centroid_fields])
        points = points.loc[points[COAST_DISTANCE].le(max(BANDS_KM))].copy()
        metadata.update(shoreline_distance_source=str(distance_path.resolve()),
                        wind_zip_scope="directions_with_centroids_within_20km")
    if points.empty:
        raise ValueError(f"No ZIPs from {directions_path.name} are eligible for wind preparation.")
    missing = points.loc[points[fields[1:]].isna().any(axis=1), ZIP]
    if not missing.empty:
        example = ", ".join(missing.head(10))
        raise ValueError(f"{directions_path.name} has missing direction or timezone values for "
                         f"{len(missing)} eligible ZIPs, including {example}.")
    points.attrs.update(metadata)
    return points.reset_index(drop=True)


def prepare_project_wind():
    points = wind_points()
    daily = prepare_wind(WIND_FOLDER, points)
    coverage = daily.groupby(ZIP, as_index=False).agg(
        days_in_window=("date", "count"), days_with_wind=("onshore_wind_ms", "count"))
    coverage["days_missing_wind"] = coverage.days_in_window - coverage.days_with_wind
    fields = [ZIP, "landward_east", "landward_north", "timezone"]
    fields.extend(name for name in (COAST_DISTANCE, "review_priority", "shoreline_reference") if name in points)
    audit = points[fields].merge(coverage, on=ZIP, validate="one_to_one")
    save_table(audit.assign(shore_directions_source=points.attrs["shore_directions_source"]), WIND_COVERAGE_FILE)
    daily.attrs.update(points.attrs)
    print(f"Projected ERA5 wind using {points.attrs['shore_directions_source']} for {len(points):,} ZIPs.", flush=True)
    return daily


def run_preparation_stage(name, process):
    try:
        output = process()
        save_table(output, name)
        print(f"Prepared {len(output):,} rows in {name}", flush=True)
        return dict(output=name, status="prepared", rows=len(output), detail="", **output.attrs)
    except (OSError, ValueError, ImportError, BadZipFile, sqlite3.Error) as error:
        print(f"{name} needs review. {error}", flush=True)
        return dict(output=name, status="needs input or review", rows=0, detail=str(error))


def rebuild_exposure(name, process):
    _, report = read_preparation_receipt(OUTPUT)
    report = [row for row in report if row["output"] != name]
    pending = dict(output=name, status="pending", rows=0, detail="")
    save_table(pd.DataFrame([*report, pending]), PREPARATION_STATUS_FILE)
    try:
        result = process()
    except (OSError, ValueError, ImportError, BadZipFile, sqlite3.Error) as error:
        failed = dict(output=name, status="needs input or review", rows=0, detail=str(error))
        save_table(pd.DataFrame([*report, failed]), PREPARATION_STATUS_FILE)
        raise
    save_table(pd.DataFrame([*report, result]), PREPARATION_STATUS_FILE)
    print("Preparation status:", OUTPUT / PREPARATION_STATUS_FILE, flush=True)


def prepare_wind_only():
    try:
        import_module("xarray")
    except ImportError as error:
        raise RuntimeError(
            f"Raw ERA5 preparation requires the packages in requirements_raw_era5.txt "
            f"in the Spyder environment. {WIND_INSTALL}"
        ) from error

    def rebuild():
        daily = prepare_project_wind()
        save_table(daily, WIND_DAY_FILE)
        print(f"Prepared {len(daily):,} rows in {WIND_DAY_FILE}", flush=True)
        return dict(output=WIND_DAY_FILE, status="prepared", rows=len(daily), detail="", **daily.attrs)

    rebuild_exposure(WIND_DAY_FILE, rebuild)


def prepare_shoreline_only():
    def rebuild():
        centroid_path = find_input(CENTROIDS)
        centroid_bytes = centroid_path.read_bytes()
        points = read_points(centroid_path, source=centroid_bytes)
        distances, _, _ = run_shoreline_preparation(SHORELINE, points, read_gulf(BLOOM_SOURCE), OUTPUT)
        return dict(output=DISTANCES, status="prepared", rows=len(distances), detail=f"Bands {BANDS_KM} km",
                    centroid_source=str(centroid_path.resolve()),
                    centroid_sha256=sha256(centroid_bytes).hexdigest())

    rebuild_exposure(DISTANCES, rebuild)
    print("Shoreline exposure tables:", OUTPUT, flush=True)


def build_centroids():
    blocks_path = find_input(POPULATION_BLOCKS)
    blocks = pd.read_csv(blocks_path, dtype={ZIP: str, "block_geoid": str})
    fields = [ZIP, "block_geoid", "latitude", "longitude", "population"]
    require(blocks, fields, blocks_path.name)
    if (not blocks.block_geoid.str.fullmatch(r"\d{15}").fillna(False).all()
            or blocks.block_geoid.duplicated().any()):
        raise ValueError("Use one record per complete census-block GEOID.")
    blocks = blocks.merge(approved_cohort()[[ZIP]], on=ZIP, validate="many_to_one")
    for value in fields[2:]:
        blocks[value] = numeric(blocks[value], value)
    if not (blocks.latitude.between(24, 31) & blocks.longitude.between(-89.25, -79.5)
            & blocks.population.ge(0) & blocks.population.mod(1).eq(0)).all():
        raise ValueError("Invalid Census block internal point or population.")
    points = sphere(blocks.latitude, blocks.longitude) * blocks.population.to_numpy()[:, None]
    sums = (pd.DataFrame(points, columns=["x", "y", "z"])
            .assign(residence_zip=blocks[ZIP], block_population=blocks.population)
            .groupby(ZIP, as_index=False).sum())
    if len(sums) != STUDY_SOURCE_ZIP_COUNT or not sums.block_population.gt(0).all():
        raise ValueError("Every approved ZIP needs populated Census blocks.")
    sums["latitude"] = np.degrees(np.arctan2(sums.z, np.hypot(sums.x, sums.y)))
    sums["longitude"] = np.degrees(np.arctan2(sums.y, sums.x))
    sums["centroid_method"] = "Population-weighted Census block internal points"
    save_table(sums[[ZIP, "latitude", "longitude", "block_population", "centroid_method"]],
               "ZIP_Population_Centroids.csv")
    print("Review", OUTPUT / "ZIP_Population_Centroids.csv", "and copy it to", CENTROIDS.parent)

def extraction_quarter_detail(path):
    fields = ["Setting", "Year", "Quarter"]
    quarters = pd.read_csv(path, usecols=fields)
    expected = {(setting, year, quarter) for setting in RESPIRATORY_WORKBOOKS
                for year in range(2013, 2024) for quarter in range(1, 5)}
    observed = set(quarters[fields].itertuples(index=False, name=None))
    missing = len(expected - observed)
    unexpected = len(observed - expected)
    duplicates = len(quarters) - len(observed)
    if missing or unexpected or duplicates:
        raise ValueError(f"{missing} missing, {unexpected} unexpected, and {duplicates} duplicate setting-quarters.")
    return "Verified 44 ED and 44 IN setting-quarters, 2013–2023. Aggregate extraction audit."


def inventory():
    now = datetime.now(timezone.utc)
    rows = []

    def mark(role, path, detail="", exists=None):
        present = path.exists() if exists is None else exists
        rows.append(dict(source=role, path=str(path), detail=detail,
                         exists=present, status="FOUND" if present else "MISSING"))
    mark("study ZIP source", find_study_zips(STUDY_ZIPS, required=False))
    mark("model cohort input", find_cohort(COHORT_FILE, STUDY_ZIPS, DATA, required=False),
         f"Requires {STUDY_SOURCE_ZIP_COUNT} residence ZIPs and county FIPS codes")
    rows.extend(geography_inventory(GEOGRAPHY, {
        "ZIP_Population_Centroids.csv": CENTROIDS,
        "Census_Blocks_for_ZIP_Centroids.csv": POPULATION_BLOCKS,
        "ZIP_Centroid_Coverage.csv": CENTROID_COVERAGE,
        "ZIP_Shore_Directions_Review.csv": SHORE_REVIEW,
        "ZIP_Shore_Directions.csv": SHORE_DIRECTIONS,
    }))
    for setting, filename in RESPIRATORY_WORKBOOKS.items():
        mark("respiratory_workbook", find_health_workbook(HEALTH / filename, required=False), setting)
        for profile in ("", "_selected_extract"):
            mark("reporting", HEALTH / "References" / f"Respiratory_{setting}{profile}_Reporting.csv")
    mark("all-patient ZIP-quarter counts", find_input(ALL_PATIENT_COUNTS, required=False))
    mark("selected diagnosis ZIP-quarter counts", selected_count_path(SELECTED_RECORD_COUNTS, required=False))
    quarter_report = QUARTERLY_EXTRACTION_REPORT
    try:
        quarter_report = find_input(quarter_report, required=False)
        detail = (extraction_quarter_detail(quarter_report) if quarter_report.is_file()
                  else "Optional aggregate extraction audit.")
    except (OSError, ValueError) as error:
        detail = f"Review quarterly extraction report. {error}"
    mark("quarterly extraction counts", quarter_report, detail)
    mark("ACS ZIP-quarter denominator", find_denominators(DENOMINATORS, DATA, HEALTH, required=False),
         "Quarterly denominators")
    for folder in (DATA / "Demographic Data", DATA):
        for path in header_files(folder, "Census 2010-2024", {".zip"}):
            with ZipFile(path) as census:
                for item in census.namelist():
                    if not item.endswith("/"):
                        mark("demographic archive", path, item)
    mark("Gulf bloom", find_input(BLOOM_SOURCE, required=False), GULF_LAYER)
    if USE_SHORELINE_BANDS:
        mark("Florida Gulf shoreline", SHORELINE, f"{BANDS_KM} km cumulative bands")
    mark("PRISM county CSV folder", PRISM_FOLDER)
    for path in sorted(PRISM_FOLDER.glob("*.csv")):
        mark("PRISM county reference", path, county_for_prism(path) or "unmatched county")
    for folder, name in [(DATA / "Ozone", OZONE_NAME), (DATA / "PM2.5", PM_NAME)]:
        try:
            with named_csv(folder, name) as stream:
                mark("EPA AQS", folder / name, ", ".join(next(csv.reader(stream))), True)
        except (FileNotFoundError, ValueError, BadZipFile) as error:
            mark("EPA AQS", folder / name, str(error), False)
    wind = describe_wind_input(DATA, OUTPUT, OUTPUT / WIND_DAY_FILE)
    rows.append(dict(source="prepared daily wind", path=wind["path"], detail=wind["detail"],
                     exists=Path(wind["path"]).is_file(), status=wind["status"]))
    mark("ERA5 archive folder", WIND_FOLDER)
    if WIND_FOLDER.is_dir():
        try:
            for path, member in wind_members(WIND_FOLDER):
                mark("ERA5 file", path, member or "")
        except BadZipFile as error:
            mark("ERA5 archive error", WIND_FOLDER, str(error), False)
    for ext in (".shp", ".dbf", ".shx", ".prj"):
        mark("sanitation source", DATA / "Sanitation Data" / f"OSTDSlayer{ext}",
             "Prepared predictor requires a verified status and inventory vintage.")
    try:
        candidate = find_disease_code_workbook(DISEASE_WORKBOOK, DATA, HEALTH, required=False)
        mark("candidate respiratory codes", candidate, "Requires clinical sign-off for principal use.")
    except ValueError as error:
        mark("candidate respiratory codes", DISEASE_WORKBOOK, str(error), False)
    name = f"source_inventory_geography_inputs_{now:%Y%m%d_%H%M%S_%f}.csv"
    save_table(pd.DataFrame(rows).assign(checked_at_utc=now.isoformat(), script=str(Path(__file__).resolve())), name)
    return OUTPUT / name


def main():
    print(f"Running: {Path(__file__).resolve()}", flush=True)
    print(f"ZIP geography folder: {GEOGRAPHY}", flush=True)
    if ACTION not in {"install", "wind", "inventory", "prepare", "centroids", "shoreline"}:
        raise ValueError("Set ACTION to install, prepare, inventory, wind, shoreline, or centroids.")
    if not DATA.is_dir():
        raise FileNotFoundError(f"Set DATA to the study folder: {DATA}")
    if ACTION == "install":
        install_inputs(DATA, OUTPUT)
        return
    if ACTION == "wind":
        prepare_wind_only()
        return
    if ACTION == "centroids":
        build_centroids()
        return
    if ACTION == "shoreline":
        prepare_shoreline_only()
        return
    if not 0 <= MIN_AQS_OBS_PERCENT <= 100 or not 1 <= MIN_AQS_DAYS <= 92:
        raise ValueError("Invalid AQS observation coverage settings.")
    print("Fresh source inventory:", inventory(), flush=True)
    if ACTION == "inventory":
        return
    try:
        selected = selected_count_path(SELECTED_RECORD_COUNTS)
        health, quarters = read_aggregate_health(
            find_input(ALL_PATIENT_COUNTS), selected,
            find_input(QUARTERLY_EXTRACTION_REPORT, required=False))
        write_health_source_audits(OUTPUT, health, quarters, selected)
        print("Health source audit:", OUTPUT / "health_source_quarter_audit.csv", flush=True)
    except (OSError, ValueError) as error:
        print(f"Health source audit needs review. {error}", flush=True)
    if not 1 <= MIN_NEARBY_AQS_DAYS <= 92 or not 0 < NEARBY_AQS_MAX_KM <= 200:
        raise ValueError("Invalid nearby-station radius or sampling-day requirement.")
    stages = [
        ("Study_ZIP_Roster_Review.csv", lambda: study_zip_review(
            find_study_zips(STUDY_ZIPS), find_denominators(DENOMINATORS, DATA, HEALTH))),
        ("PRISM_County_Quarter.csv", lambda: prepare_prism(PRISM_FOLDER)),
        ("Ozone_Monitor_County_Coverage.csv", lambda: prepare_aqs(DATA / "Ozone", "ozone",
            regional_csv=REGIONAL_OZONE_CSV)),
        ("PM25_Monitor_County_Coverage.csv", lambda: prepare_aqs(DATA / "PM2.5", "pm25",
            regional_csv=REGIONAL_PM25_CSV)),
        ("Ozone_ZIP_Quarter.csv", lambda: prepare_aqs(DATA / "Ozone", "ozone",
            approved_points(), REGIONAL_OZONE_CSV)),
        ("PM25_ZIP_Quarter.csv", lambda: prepare_aqs(DATA / "PM2.5", "pm25",
            approved_points(), REGIONAL_PM25_CSV)),
    ]
    if not USE_SHORELINE_BANDS:
        stages.append(("Bloom_ZIP_Day.csv", lambda: prepare_bloom(BLOOM_SOURCE, approved_points(), BLOOM_RADIUS_KM)))
    _, prior = read_preparation_receipt(OUTPUT)
    staged_names = {name for name, _ in stages}
    report = [dict(output=name, status="pending", rows=0, detail="") for name, _ in stages]
    report.extend(row for row in prior if row["output"] not in staged_names)
    save_table(pd.DataFrame(report), PREPARATION_STATUS_FILE)
    save_table(pd.DataFrame([{"first_date": WINDOW[0], "last_date": WINDOW[1],
        "shoreline_bands_km": ",".join(map(str, BANDS_KM)) if USE_SHORELINE_BANDS else None,
        "shore_anchor_match_km": JOIN_DISTANCE_KM if USE_SHORELINE_BANDS else None,
        "legacy_bloom_radius_km": BLOOM_RADIUS_KM if not USE_SHORELINE_BANDS else None,
        "minimum_aqs_observation_percent": MIN_AQS_OBS_PERCENT,
        "minimum_aqs_county_days": MIN_AQS_DAYS, "use_nearby_aqs": USE_NEARBY_AQS,
        "nearby_aqs_max_km": NEARBY_AQS_MAX_KM, "minimum_nearby_aqs_station_days": MIN_NEARBY_AQS_DAYS}]), "source_preparation_parameters.csv")
    for i, (name, process) in enumerate(stages):
        report[i] = run_preparation_stage(name, process)
        save_table(pd.DataFrame(report), PREPARATION_STATUS_FILE)
    print("Preparation status:", OUTPUT / PREPARATION_STATUS_FILE, flush=True)


if __name__ == "__main__":
    main()
