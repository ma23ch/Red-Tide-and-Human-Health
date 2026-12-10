"""Open in Spyder and press F5 to analyze Neurological selected records."""

import os
from pathlib import Path

from red_tide_paths import DEFAULT_DATA
from run_models import run_models


DATA = Path(os.environ.get("RED_TIDE_DATA_ROOT", str(DEFAULT_DATA)))
ACTION = "run"  # Set to "audit" to check inputs and coverage without fitting.
SETTINGS = ("ED", "IN")
MODELS = ("DLNM", "XGBoost")
BANDS_KM = (5, 10, 20)
THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
MIN_BLOOM_DAYS = 1
DLNM_EXTRA_ADJUSTERS = ()  # Example sensitivity: ("ozone_ppb", "pm25_ug_m3").
WRITE_PREDICTIONS = False


if __name__ == "__main__":
    run_models("Neurological", DATA, ACTION, SETTINGS, MODELS, BANDS_KM, THREADS,
               MIN_BLOOM_DAYS, DLNM_EXTRA_ADJUSTERS, WRITE_PREDICTIONS)
