"""Locate prepared Florida Gulf shoreline inputs and verify centroid provenance."""

from hashlib import sha256

from red_tide_paths import ZIP_GEOGRAPHY_FOLDER, find_input
from red_tide_wind import CENTROID_FILE, read_preparation_receipt


BANDS_KM = (5, 10, 20)
DISTANCES = "ZIP_Shoreline_Distances.csv"
COAST_DISTANCE = "shoreline_distance_km"


def band_folder(prepared_dir, band):
    if band not in BANDS_KM:
        raise ValueError(f"Choose a shoreline band from {BANDS_KM} km.")
    return prepared_dir / f"Shoreline_{int(band):02d}km"


def validate_shoreline_preparation(data, prepared):
    """Check the shoreline status and centroid provenance when recorded."""
    _, report = read_preparation_receipt(prepared)
    entry = next((row for row in report if row["output"] == DISTANCES), None)
    if entry is None:
        return
    if entry["status"] != "prepared":
        raise ValueError('Shoreline preparation is incomplete. Install the bundled inputs or run ACTION = "shoreline".')
    fingerprint = entry.get("centroid_sha256")
    if fingerprint:
        centroid_file = find_input(data / ZIP_GEOGRAPHY_FOLDER / CENTROID_FILE)
        if sha256(centroid_file.read_bytes()).hexdigest() != fingerprint:
            raise ValueError('Population centroids changed since shoreline preparation. Reinstall the bundle if the '
                             'coordinates match, or run ACTION = "shoreline" to rebuild.')
