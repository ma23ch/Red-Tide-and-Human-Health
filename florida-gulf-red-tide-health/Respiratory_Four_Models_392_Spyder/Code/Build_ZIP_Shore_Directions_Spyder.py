"""Convert reviewed Gulf-shore landward bearings to model-ready wind directions."""

import csv
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from respiratory_file_paths import ZIP_GEOGRAPHY_FOLDER, find_input
from respiratory_study_inputs import STUDY_COHORT_FILENAME, STUDY_SOURCE_ZIP_COUNT, find_cohort, read_zip_source
from shoreline_exposure import BANDS_KM, COAST_DISTANCE, DISTANCES


DATA = Path(os.environ.get(
    "RED_TIDE_DATA_ROOT",
    (Path.home() / "Red Tide" / "Data"),
))
GEOGRAPHY = DATA / ZIP_GEOGRAPHY_FOLDER
COHORT = DATA / "County" / "StudyCounties" / STUDY_COHORT_FILENAME
REVIEW = GEOGRAPHY / "ZIP_Shore_Directions_Review.csv"
OUTPUT = GEOGRAPHY / "ZIP_Shore_Directions.csv"
EXPECTED_ZIPS = STUDY_SOURCE_ZIP_COUNT
DISTANCE_CSV = DATA / "ML Models" / "Prepared Respiratory Inputs" / DISTANCES
ZIP = "residence_zip"
BEARING = "shoreline_bearing_landward_deg"
REFERENCE = "shoreline_reference"
TIMEZONES = {"America/New_York", "America/Chicago"}


def read_zip_rows(path, fields):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        missing = set(fields) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name} is missing {', '.join(sorted(missing))}.")
        rows = {}
        for row in reader:
            zipcode = (row[ZIP] or "").strip()
            if len(zipcode) != 5 or not zipcode.isascii() or not zipcode.isdecimal() or zipcode.startswith("00"):
                raise ValueError(f"{path.name} contains an invalid residence ZIP {zipcode!r}.")
            if zipcode in rows:
                raise ValueError(f"{path.name} contains duplicate ZIP {zipcode}.")
            rows[zipcode] = row
    return rows


def wind_directions(cohort, review):
    directions = []
    issues = []
    for zipcode in sorted(cohort):
        row = review.get(zipcode)
        if row is None:
            issues.append(f"{zipcode}: no review row")
            continue
        timezone = (row["timezone"] or "").strip()
        reference = (row.get(REFERENCE) or "").strip()
        try:
            bearing = float(row[BEARING])
        except (ValueError, TypeError):
            bearing = math.nan
        missing = []
        if timezone not in TIMEZONES:
            missing.append("Eastern or Central timezone")
        if not 0 <= bearing < 360:
            missing.append("landward bearing from 0 to less than 360 degrees")
        if missing:
            issues.append(f"{zipcode}: {', '.join(missing)}")
            continue
        radians = math.radians(bearing)
        directions.append((zipcode, f"{math.sin(radians):.8f}", f"{math.cos(radians):.8f}",
                           timezone, bearing, reference))
    if issues:
        print("\n".join(issues), flush=True)
        raise ValueError(f"{len(issues)} approved ZIPs need shoreline review. Complete {REVIEW.name} and rerun.")
    return directions


def main():
    cohort_path = find_cohort(COHORT, COHORT.with_name("StudyZips.csv"), DATA)
    cohort = read_zip_source(cohort_path)[ZIP]
    if len(cohort) != EXPECTED_ZIPS:
        raise ValueError(f"{cohort_path.name} has {len(cohort)} ZIPs. Choose the approved {EXPECTED_ZIPS}-ZIP list.")
    distance_path = find_input(DISTANCE_CSV)
    distance_rows = read_zip_rows(distance_path, [ZIP, COAST_DISTANCE])
    missing = set(cohort) - set(distance_rows)
    if missing:
        raise ValueError(f"{len(missing)} approved ZIPs have no shoreline distance in {distance_path.name}.")
    distances = {zipcode: float(distance_rows[zipcode][COAST_DISTANCE] or "nan") for zipcode in cohort}
    if any(not math.isfinite(value) or value < 0 for value in distances.values()):
        raise ValueError(f"{distance_path.name} must contain valid shoreline distances for the approved ZIPs.")
    coastal_zips = [zipcode for zipcode, distance in distances.items() if distance <= max(BANDS_KM)]
    if not coastal_zips:
        raise ValueError("No approved ZIP centroids are inside the outer shoreline band.")
    review = read_zip_rows(find_input(REVIEW), [ZIP, BEARING, "timezone"])
    directions = wind_directions(coastal_zips, review)
    with NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=OUTPUT.parent,
                            delete=False) as target:
        temporary = Path(target.name)
        try:
            writer = csv.writer(target)
            writer.writerow([ZIP, "landward_east", "landward_north", "timezone", BEARING, REFERENCE])
            writer.writerows(directions)
            target.close()
            temporary.replace(OUTPUT)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Wrote {len(directions)} reviewed ZIP directions to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
