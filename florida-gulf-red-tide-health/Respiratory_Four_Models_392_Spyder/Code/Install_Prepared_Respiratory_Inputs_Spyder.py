"""Install the bundled 2013–2023 wind, Gulf bloom, shoreline, and EPA air quality inputs.

Open this script in Spyder and press F5. Keep the extracted package together.
The installer uses only the Python standard library.
"""

from hashlib import sha256
from io import StringIO
from math import isclose
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import csv
import os
import re

from respiratory_file_paths import DEFAULT_DATA, ZIP_GEOGRAPHY_FOLDER, WIND_DIRECTIONS_FILE, find_input
from respiratory_wind_inputs import (
    CENTROID_FILE, PREPARATION_STATUS_FILE, WIND_COVERAGE_FILE, WIND_DAY_FILE, read_preparation_receipt,
)

DATA = Path(os.environ.get("RED_TIDE_DATA_ROOT", DEFAULT_DATA))
BUNDLE = Path(__file__).resolve().parents[1] / "Prepared_Data" / "ML Models" / "Prepared Respiratory Inputs"
DISTANCES = "ZIP_Shoreline_Distances.csv"
SHORE_COVERAGE = "ZIP_Shoreline_Bloom_Coverage.csv"
BLOOM_TABLES = tuple(Path(f"Shoreline_{band:02d}km") / "Bloom_ZIP_Day.csv" for band in (5, 10, 20))
CENTROID_KEYS = "Wind_Centroid_Keys.csv"
AIR_TABLES = ("Ozone_ZIP_Quarter.csv", "PM25_ZIP_Quarter.csv")
ZIP = "residence_zip"
DIRECTION_FIELDS = ("landward_east", "landward_north", "timezone")
CENTROID_FIELDS = ("latitude", "longitude")
RECEIPT_FIELDS = (
    "output", "status", "rows", "detail", "shore_directions_source",
    "shore_directions_sha256", "centroid_source", "centroid_sha256",
    "wind_zip_scope", "shoreline_distance_source",
)


def index_zip_csv(path, fields):
    raw = path.read_bytes()
    reader = csv.DictReader(StringIO(raw.decode("utf-8-sig"), newline=""))
    missing = set((ZIP, *fields)) - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"{path.name} is missing columns {', '.join(sorted(missing))}.")
    rows = {}
    for row in reader:
        zipcode = (row[ZIP] or "").strip()
        if not re.fullmatch(r"(?!00)[0-9]{5}", zipcode) or zipcode in rows:
            raise ValueError(f"{path.name} has a blank, invalid, or duplicate ZIP on line {reader.line_num}.")
        rows[zipcode] = row
    return raw, rows


def match_geography(expected, actual, fields, tolerance, file, exact_zip_set=False):
    differences = []
    for zipcode, values in expected.items():
        observed = actual.get(zipcode)
        if observed is None:
            differences.append(zipcode)
            continue
        for field in fields:
            expected_value = values[field]
            actual_value = observed[field]
            if field == "timezone":
                matches = (actual_value or "").strip() == expected_value
            else:
                try:
                    matches = isclose(float(actual_value), float(expected_value), rel_tol=0, abs_tol=tolerance)
                except (TypeError, ValueError):
                    matches = False
            if not matches:
                differences.append(zipcode)
                break
    if exact_zip_set:
        differences.extend(sorted(actual.keys() - expected.keys()))
    if differences:
        examples = ", ".join(differences[:8])
        raise ValueError(
            f"{file.name} differs from the inputs used for the prepared wind tables for "
            f"{len(differences)} ZIPs, including {examples}. Check the geography file or "
            "rebuild from your ERA5 archives using the current geography."
        )


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def install_inputs(data, output):
    if not data.is_dir():
        raise FileNotFoundError(f"Set DATA at the top of the Spyder script to your project folder. Current value is {data}")
    files = (Path(WIND_DAY_FILE), Path(DISTANCES), Path(SHORE_COVERAGE), *BLOOM_TABLES, *map(Path, AIR_TABLES))
    missing_files = [str(path) for path in files if not (BUNDLE / path).is_file()]
    if missing_files:
        raise FileNotFoundError(f"Extract the entire package. Missing prepared files {', '.join(missing_files)}.")

    geography = data / ZIP_GEOGRAPHY_FOLDER
    directions_path = find_input(geography / WIND_DIRECTIONS_FILE)
    centroid_path = find_input(geography / CENTROID_FILE)
    directions_raw, directions = index_zip_csv(directions_path, DIRECTION_FIELDS)
    centroids_raw, centroids = index_zip_csv(centroid_path, CENTROID_FIELDS)
    _, coverage = index_zip_csv(BUNDLE / WIND_COVERAGE_FILE,
                                (*DIRECTION_FIELDS, "days_in_window", "days_with_wind"))
    _, wind_keys = index_zip_csv(BUNDLE / CENTROID_KEYS, CENTROID_FIELDS)
    _, shore_keys = index_zip_csv(BUNDLE / DISTANCES, CENTROID_FIELDS)
    if len(wind_keys) != 291 or coverage.keys() != wind_keys.keys() or not wind_keys.keys() <= shore_keys.keys():
        raise ValueError("The bundled geography tables are incomplete. Extract the original full ZIP.")
    match_geography(coverage, directions, DIRECTION_FIELDS, 1e-8, directions_path, exact_zip_set=True)
    match_geography(wind_keys, centroids, CENTROID_FIELDS, 1e-6, centroid_path)
    match_geography(shore_keys, centroids, CENTROID_FIELDS, 1e-6, centroid_path)

    total = sum(int(row["days_in_window"]) for row in coverage.values())
    complete = sum(int(row["days_with_wind"]) for row in coverage.values())
    receipt_fields, old_rows = read_preparation_receipt(output)
    receipt_fields = list(dict.fromkeys([*receipt_fields, *RECEIPT_FIELDS]))
    old_rows = [row for row in old_rows if row["output"] not in {WIND_DAY_FILE, DISTANCES, *AIR_TABLES}]
    wind_entry = dict(
        output=WIND_DAY_FILE, status="prepared", rows=total,
        detail="Bundled ERA5 wind from 11 archives, 2013–2023. Incomplete local days are missing.",
        shore_directions_source=str(directions_path.resolve()),
        shore_directions_sha256=sha256(directions_raw).hexdigest(),
        centroid_source=str(centroid_path.resolve()),
        centroid_sha256=sha256(centroids_raw).hexdigest(),
        wind_zip_scope="directions_with_centroids_within_20km",
        shoreline_distance_source=str((output / DISTANCES).resolve()),
    )
    shoreline_entry = dict(
        output=DISTANCES, status="prepared", rows=len(shore_keys),
        detail="Bundled Gulf shoreline distances and ZIP-day bloom at 5, 10, and 20 km.",
        centroid_source=wind_entry["centroid_source"],
        centroid_sha256=wind_entry["centroid_sha256"],
    )
    air_entries = [
        dict(output=name, status="prepared", rows=len(shore_keys) * 44,
             detail="Bundled EPA AQS ZIP-quarter station assignment, 50 km maximum.",
             centroid_source=wind_entry["centroid_source"], centroid_sha256=wind_entry["centroid_sha256"])
        for name in AIR_TABLES
    ]
    pending = [dict(output=name, status="pending", rows=0) for name in (WIND_DAY_FILE, DISTANCES, *AIR_TABLES)]
    for row in coverage.values():
        row["shore_directions_source"] = wind_entry["shore_directions_source"]
        for field in ("review_priority", "shoreline_reference"):
            if field in row and field in directions[row[ZIP]]:
                row[field] = directions[row[ZIP]][field]

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".exposures_install_", dir=output) as folder:
        staged = Path(folder)
        for path in files:
            (staged / path).parent.mkdir(parents=True, exist_ok=True)
            copyfile(BUNDLE / path, staged / path)
        write_csv(staged / WIND_COVERAGE_FILE, list(next(iter(coverage.values()))), coverage.values())
        write_csv(staged / "pending.csv", receipt_fields, [*old_rows, *pending])
        write_csv(staged / PREPARATION_STATUS_FILE, receipt_fields, [*old_rows, wind_entry, shoreline_entry, *air_entries])
        if directions_path.read_bytes() != directions_raw or centroid_path.read_bytes() != centroids_raw:
            raise ValueError("The geography files changed during installation. Rerun the installer.")
        (staged / "pending.csv").replace(output / PREPARATION_STATUS_FILE)
        for path in (*files, Path(WIND_COVERAGE_FILE)):
            (output / path).parent.mkdir(parents=True, exist_ok=True)
            (staged / path).replace(output / path)
        (staged / PREPARATION_STATUS_FILE).replace(output / PREPARATION_STATUS_FILE)

    print(f"Prepared {total:,} ZIP-days for {len(coverage)} wind ZIPs. Complete wind values for {complete:,} ZIP-days.")
    print("Installed Gulf shoreline distances and ZIP-day bloom tables at 5, 10, and 20 km.")
    print("Installed ZIP-quarter ozone and PM2.5 station assignments.")
    print("Prepared respiratory inputs:", output)


def main():
    install_inputs(DATA, DATA / "ML Models" / "Prepared Respiratory Inputs")


if __name__ == "__main__":
    try:
        main()
    except PermissionError as error:
        path = error.filename2 or error.filename
        raise SystemExit(f"Access to {path} was blocked. Close the file if it is open, then run again.") from error
    except (OSError, ValueError, csv.Error) as error:
        raise SystemExit(str(error)) from error
