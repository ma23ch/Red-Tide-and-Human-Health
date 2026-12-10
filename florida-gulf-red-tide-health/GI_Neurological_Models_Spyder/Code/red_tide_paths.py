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


