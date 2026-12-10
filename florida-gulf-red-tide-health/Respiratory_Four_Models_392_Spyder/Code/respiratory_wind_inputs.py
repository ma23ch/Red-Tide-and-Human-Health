"""Resolve the shared daily wind input and verify its geography provenance."""

import csv
from hashlib import sha256

from respiratory_file_paths import WIND_DIRECTIONS_FILE, ZIP_GEOGRAPHY_FOLDER, find_input

WIND_DAY_FILE = "Wind_ZIP_Day.csv"
WIND_COVERAGE_FILE = "Wind_ZIP_Coverage.csv"
PREPARATION_STATUS_FILE = "source_preparation_status.csv"
CENTROID_FILE = "ZIP_Population_Centroids.csv"
WIND_INSTALL = "Run Install_Prepared_Respiratory_Inputs_Spyder.py to load the bundled wind tables."
WIND_REBUILD = 'Run Prepare_Respiratory_Source_Inputs_Spyder.py with ACTION = "wind" to rebuild from ERA5.'


def read_preparation_receipt(prepared):
    """Return existing status rows, retaining other stages and their columns."""
    path = prepared / PREPARATION_STATUS_FILE
    if not path.is_file():
        return [], []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if fields and not {"output", "status"}.issubset(fields):
            raise ValueError(f"{path.name} is missing its output or status column.")
        rows = list(reader)
    if any(None in row for row in rows):
        raise ValueError(f"{path.name} has a row with extra fields.")
    return fields, rows


def describe_wind_input(data, prepared, selected):
    """Return the input path, preparation state, and geography checks for a model."""
    expected = prepared / WIND_DAY_FILE
    geography = data / ZIP_GEOGRAPHY_FOLDER
    directions = geography / WIND_DIRECTIONS_FILE
    centroids = geography / CENTROID_FILE
    details = dict(path=str(selected), usable=False, status="NOT_PREPARED",
                   detail=WIND_INSTALL, shore_directions_path=str(directions),
                   centroid_path=str(centroids))
    if selected != expected and selected.is_file():
        return dict(details, usable=True, status="REVIEWED_DAILY_INPUT", detail="Configured daily wind table.")
    try:
        _, records = read_preparation_receipt(prepared)
    except (OSError, ValueError, csv.Error) as error:
        return dict(details, status="RECEIPT_UNAVAILABLE", detail=f"{error} {WIND_INSTALL}")
    entries = [row for row in records if row["output"] == WIND_DAY_FILE]
    if len(entries) > 1:
        return dict(details, status="AMBIGUOUS_RECEIPT",
                    detail=f"The wind table has multiple preparation entries. {WIND_INSTALL}")
    if not entries:
        return details
    row = entries[0]
    if row["status"] != "prepared":
        why = row.get("detail") or f"Wind preparation status is {row['status']}."
        return dict(details, detail=f"{why} {WIND_INSTALL}")
    if not expected.is_file():
        return dict(details, detail=f"{WIND_DAY_FILE} is missing. {WIND_INSTALL}")
    if not row.get("shore_directions_sha256"):
        return dict(details, usable=True, status="LEGACY_PREPARED",
                    detail=f"Earlier wind preparation without a direction-file fingerprint. {WIND_INSTALL}")

    for path, name, status in (
        (directions, "shore_directions", "DIRECTIONS"),
        (centroids, "centroid", "CENTROID"),
    ):
        fingerprint = row.get(f"{name}_sha256")
        if not fingerprint:
            continue
        try:
            path = find_input(path)
            current = sha256(path.read_bytes()).hexdigest()
        except (OSError, ValueError) as error:
            return dict(details, status=f"{status}_UNAVAILABLE", detail=str(error))
        details[f"{name}_path"] = str(path)
        details[f"{name}_sha256"] = fingerprint
        if current != fingerprint:
            return dict(details, status=f"STALE_{status}",
                        detail=f"{path.name} changed since daily wind was prepared. "
                               f"{WIND_INSTALL} {WIND_REBUILD}")
    message = "Daily wind matches the current ZIP directions and population centroids."
    if not row.get("centroid_sha256"):
        message = "Daily wind matches the current ZIP directions CSV. The older receipt tracks directions."
    return dict(details, usable=True, status="PREPARED", detail=message)
