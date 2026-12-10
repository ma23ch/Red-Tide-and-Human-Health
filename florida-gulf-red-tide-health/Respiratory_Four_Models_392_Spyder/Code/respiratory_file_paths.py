"""Resolve the project paths and describe the status of each geography file."""

from pathlib import Path
import re

DEFAULT_DATA = Path((Path.home() / "Red Tide" / "Data"))
ZIP_GEOGRAPHY_FOLDER = "Red_Tide_ZIP_Geography_Inputs"
ZIP_GEOGRAPHY_ROLES = {
    "ZIP_Population_Centroids.csv": "ZIP population centroids",
    "Census_Blocks_for_ZIP_Centroids.csv": "Optional centroid construction input",
    "ZIP_Centroid_Coverage.csv": "ZIP centroid coverage audit",
    "ZIP_Shore_Directions_Review.csv": "Shoreline bearing and timezone review",
    "ZIP_Shore_Directions.csv": "Landward directions and timezones",
}
ZIP_GEOGRAPHY_FILES = tuple(ZIP_GEOGRAPHY_ROLES)
WIND_DIRECTIONS_FILE = "ZIP_Shore_Directions.csv"


def find_input(path, alternatives=(), required=True):
    """Prefer the requested file, with support for a unique numbered copy."""
    for location in dict.fromkeys((path, *alternatives)):
        if location.is_file():
            return location
        copies = sorted(
            candidate for candidate in location.parent.glob("*")
            if candidate.is_file() and candidate.suffix.casefold() == location.suffix.casefold()
            and re.sub(r"\s*\(\d+\)$", "", candidate.stem).casefold() == location.stem.casefold()
        )
        if len(copies) == 1:
            return copies[0]
        if copies:
            raise ValueError(f"Multiple copies of {location.name} in {location.parent}. "
                             "Select the intended file explicitly.")
    if required:
        raise FileNotFoundError(f"Input file not found: {path}")
    return path


def geography_inventory(folder, configured=None):
    """Check the same inputs used by the prep and shoreline scripts."""
    overrides = configured or {}
    rows = []
    for filename, role in ZIP_GEOGRAPHY_ROLES.items():
        expected = overrides.get(filename, folder / filename)
        path = expected
        present = False
        detail = ""
        try:
            path = find_input(expected, required=False)
        except ValueError as error:
            status = "AMBIGUOUS"
            detail = str(error)
        else:
            present = path.is_file()
            if present:
                status = "FOUND"
                if path != expected:
                    detail = f"Using {path.name}"
            elif filename == WIND_DIRECTIONS_FILE:
                status = "PENDING_REVIEW"
                detail = "Run Build_ZIP_Shore_Directions_Spyder.py after entering the landward bearings."
            else:
                status = "MISSING"
                similar = sorted(candidate.name for candidate in expected.parent.glob("*")
                                 if candidate.is_file()
                                 and candidate.name.casefold().startswith(expected.stem.casefold()))
                detail = f"Similar filenames: {', '.join(similar)}" if similar else "Expected a CSV at this path."
        rows.append(dict(source=role, path=str(path), exists=present, status=status, detail=detail))
    return rows
