"""Build Florida Gulf shoreline distance and ZIP-day bloom inputs."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from respiratory_file_paths import ZIP_GEOGRAPHY_FOLDER, find_input
from respiratory_wind_inputs import CENTROID_FILE, read_preparation_receipt


BANDS_KM = (5, 10, 20)
DISTANCES = "ZIP_Shoreline_Distances.csv"
BLOOM_DAILY = "Bloom_ZIP_Day.csv"
ZIP = "residence_zip"
COAST_DISTANCE = "shoreline_distance_km"
COAST_ALONG_XY = ["shoreline_easting_m", "shoreline_northing_m"]
SHORELINE_FILE = "Florida_Gulf_Shoreline.geojson"
JOIN_DISTANCE_KM = 10.0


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
def read_shoreline(path):
    from pyproj import Transformer
    from shapely import transform
    from shapely.geometry import shape

    with Path(path).open(encoding="utf-8") as stream:
        collection = json.load(stream)
    records = collection.get("features", [])
    if not records:
        raise ValueError(f"{path.name} contains no shoreline features.")
    lines = [shape(feature["geometry"]) for feature in records]
    if any(line.is_empty or line.geom_type not in {"LineString", "MultiLineString"} for line in lines):
        raise ValueError("Use a WGS 84 Gulf shoreline GeoJSON with line geometries.")
    if any(not (-90 < line.bounds[0] <= line.bounds[2] < -78 and
                23 < line.bounds[1] <= line.bounds[3] < 32) for line in lines):
        raise ValueError("Shoreline bounds must be WGS 84 longitude and latitude for the Florida Gulf Coast.")
    project = Transformer.from_crs(4326, 6439, always_xy=True)
    return transform(lines, project.transform, interleaved=False), project


def distances_to_shoreline(frame, lines, project):
    from shapely import STRtree, distance, get_parts, get_point, points, shortest_line, get_x, get_y

    values = frame[["longitude", "latitude"]].apply(pd.to_numeric, errors="raise")
    if not (np.isfinite(values).all().all() and values.longitude.between(-180, 180).all()
            and values.latitude.between(-90, 90).all()):
        raise ValueError("Invalid shoreline-distance point coordinates.")
    locations = points(*project.transform(values.longitude.to_numpy(), values.latitude.to_numpy()))
    segments = get_parts(lines)
    tree = STRtree(segments)
    nearest = segments[tree.nearest(locations)]
    foot = get_point(shortest_line(locations, nearest), 1)
    # The shortest line is zero-length when a point falls directly on the shoreline.
    meters = distance(locations, nearest)
    labels = [f"0–{BANDS_KM[0]}", *[f">{low}–{high}" for low, high in zip(BANDS_KM, BANDS_KM[1:])],
              f">{BANDS_KM[-1]}"]
    smallest_band = pd.cut(meters / 1000, [0, *BANDS_KM, np.inf], include_lowest=True, labels=labels)
    return frame.assign(shoreline_distance_km=meters / 1000,
                        shoreline_easting_m=get_x(foot), shoreline_northing_m=get_y(foot),
                        shoreline_ring_km=smallest_band)


def prepare_bloom_bands(bloom, zips, join_distance_km=JOIN_DISTANCE_KM):
    from scipy.spatial import cKDTree

    if not np.isfinite(join_distance_km) or join_distance_km <= 0:
        raise ValueError("Shoreline matching distance must be positive.")
    frames = {}
    for band in BANDS_KM:
        receptors = zips.loc[zips[COAST_DISTANCE].le(band)]
        samples = bloom.loc[bloom[COAST_DISTANCE].le(band)]
        fields = [ZIP, "date", "bloom_cells_l", "bloom_samples", "shoreline_band_km", "shore_match_km"]
        if receptors.empty or samples.empty:
            frames[band] = pd.DataFrame(columns=fields)
            continue
        matches = cKDTree(samples[COAST_ALONG_XY].to_numpy()).query_ball_point(
            receptors[COAST_ALONG_XY].to_numpy(), r=1000 * join_distance_km)
        pieces = [samples.iloc[idx][["date", "cells_l"]].assign(residence_zip=zipcode)
                  for zipcode, idx in zip(receptors[ZIP], matches) if len(idx)]
        if not pieces:
            frames[band] = pd.DataFrame(columns=fields)
            continue
        days = pd.concat(pieces, ignore_index=True).groupby([ZIP, "date"], as_index=False).agg(
            bloom_cells_l=("cells_l", "mean"), bloom_samples=("cells_l", "size"))
        frames[band] = days.assign(shoreline_band_km=band, shore_match_km=join_distance_km)[fields]
    return frames


def coverage_by_zip(zips, frames):
    review = zips[[ZIP, COAST_DISTANCE, "shoreline_ring_km"]].copy()
    for band, daily in frames.items():
        exposure = daily.assign(quarter=pd.to_datetime(daily.date).dt.to_period("Q"))
        quarters = exposure[[ZIP, "quarter"]].drop_duplicates()
        earlier = quarters.assign(quarter=quarters.quarter.sub(1))
        paired = quarters.merge(earlier, on=[ZIP, "quarter"], validate="one_to_one")
        for label, counts in (("sample_days", exposure.groupby(ZIP).size()),
                              ("sample_quarters", quarters.groupby(ZIP).size()),
                              ("current_and_prior_quarters", paired.groupby(ZIP).size())):
            review[f"shore{band}km_{label}"] = review[ZIP].map(counts).fillna(0).astype(int)
    return review


def run_shoreline_preparation(lines_path, points, samples, out, join_distance_km=JOIN_DISTANCE_KM):
    if not points[ZIP].is_unique:
        raise ValueError("Use one population centroid per residence ZIP.")
    lines, project = read_shoreline(lines_path)
    zips = distances_to_shoreline(points[[ZIP, "latitude", "longitude"]], lines, project)
    zips["shoreline_source"] = lines_path.name
    bloom = distances_to_shoreline(samples, lines, project)
    frames = prepare_bloom_bands(bloom, zips, join_distance_km)
    coverage = coverage_by_zip(zips, frames)
    out.mkdir(parents=True, exist_ok=True)
    zips.to_csv(out / DISTANCES, index=False)
    coverage.to_csv(out / "ZIP_Shoreline_Bloom_Coverage.csv", index=False)
    for band, daily in frames.items():
        target = band_folder(out, band)
        target.mkdir(parents=True, exist_ok=True)
        daily.to_csv(target / BLOOM_DAILY, index=False)
    return zips, bloom, coverage
