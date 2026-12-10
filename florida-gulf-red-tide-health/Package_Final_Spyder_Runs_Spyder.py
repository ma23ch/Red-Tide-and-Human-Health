"""Package completed selected-record DLNM and XGBoost outputs from Spyder."""

import csv
from datetime import datetime
from io import StringIO
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


DATA = Path(os.environ.get(
    "RED_TIDE_DATA_ROOT",
    (Path.home() / "Red Tide" / "Data"),
))
MODEL_ROOT = DATA / "ML Models"

# Optional exact selections for manuscript figures. Each key is
# (outcome, setting, model, shoreline distance in km). Values may be a
# run folder name inside the corresponding model folder or its full path.
PINNED_RUNS = {
    # ("Respiratory", "ED", "XGBoost", 10): "run_selected_extract_shore10km_20261204_161922_735613",
}

OUTCOMES = ("Respiratory", "GI", "Neurological")
SETTINGS = ("ED", "IN")
MODELS = ("DLNM", "XGBoost")
BANDS_KM = (5, 10, 20)
FILE_REQUIREMENTS = {
    "DLNM": ("model_fit_status.csv", "rate_ratio_curves.csv", "rate_ratio_contrasts.csv"),
    "XGBoost": ("prediction_status.csv", "heldout_metrics.csv", "heldout_calibration.csv",
                "bloom_added_predictive_value.csv"),
}
OPTIONAL_COMMON = ("quarter_coverage.csv", "covariate_nonmissing_by_year.csv",
                   "health_source_quarter_audit.csv", "source_join_audit.csv")
OPTIONAL_MODEL = {
    "DLNM": ("joint_lag_support.csv", "lag_exposure_support.csv", "lag_correlation.csv",
             "adjacent_quarter_residual_correlation.csv", "dlnm_zero_event_zip_audit.csv"),
    "XGBoost": ("rolling_validation.csv", "baseline_encoding.json", "environment_encoding.json",
                "environment_plus_bloom_encoding.json"),
}
FAMILIES = list(product(OUTCOMES, SETTINGS, MODELS, BANDS_KM))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_run(folder, outcome, setting, model, band):
    files = ("run_settings.json", *FILE_REQUIREMENTS[model])
    missing = [name for name in files if not (folder / name).is_file()]
    if missing:
        raise ValueError(f"missing {', '.join(missing)}")

    metadata = json.loads((folder / "run_settings.json").read_text(encoding="utf-8-sig"))
    expected = {
        "setting": setting, "model": model, "shoreline_band_km": band,
        "profile": "selected_extract", "outcome_years": [2013, 2023],
    }
    if metadata.get("action", "run") != "run" or any(metadata.get(key) != val for key, val in expected.items()):
        raise ValueError("run settings do not match the requested model, setting, years and shoreline band")
    # Earlier respiratory scripts identify the outcome in the parent folder.
    observed = metadata.get("disease")
    if observed is None and folder.parent.name == f"Respiratory_{setting}_{model}":
        observed = "Respiratory"
    if observed != outcome:
        raise ValueError(f"run settings identify a different outcome ({observed!r})")

    if model == "DLNM":
        statuses = read_csv(folder / "model_fit_status.csv")
        primary = [r for r in statuses if r.get("model") == "negative_binomial_dlnm"]
        if len(primary) != 1 or primary[0].get("status") != "ok":
            raise ValueError("the primary negative-binomial fit did not complete")
        fitted_n, holdout_n = int(primary[0]["n"]), ""
        wind = next((r["status"] for r in statuses if r.get("model") == "wind_modifier_lag0"), "unavailable")
    else:
        temporal = [r for r in read_csv(folder / "prediction_status.csv") if r.get("scenario") == "temporal"]
        if len(temporal) != 1 or temporal[0].get("status") != "ok":
            raise ValueError("the temporal holdout did not complete")
        fitted_n, holdout_n, wind = "", int(temporal[0]["test_rows"]), ""

    optional = (*OPTIONAL_COMMON, *OPTIONAL_MODEL[model])
    files += tuple(name for name in optional if (folder / name).is_file())
    status = {
        "eligible_zip_quarters": metadata.get("eligible_rows", ""),
        "dlnm_fit_zip_quarters": fitted_n,
        "wind_fit_status": wind,
        "xgboost_holdout_zip_quarters": holdout_n,
    }
    return files, status


def locate_run(root, key, pin):
    outcome, setting, model, band = key
    family = f"{outcome}_{setting}_{model}"
    if outcome != "Respiratory":
        family = f"GI_Neurological_Models/{family}"
    base = root / family
    if pin is not None:
        configured = Path(pin).expanduser()
        candidates = [configured if configured.is_absolute() else base / configured]
    else:
        candidates = sorted(base.glob(f"run_selected_extract_shore{band:02d}km_*"), reverse=True)
    errors = []
    for folder in candidates:
        try:
            files, status = check_run(folder, *key)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{folder.name} ({exc})")
            continue
        return folder, files, status, family, errors
    notes = "; ".join(errors[:3]) or f"no matching run folders in {base}"
    raise ValueError(notes)


def package_runs(root=MODEL_ROOT, pinned=None, destination=None):
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Set MODEL_ROOT to the folder containing your model outputs. Checked {root}")
    pinned = {} if pinned is None else pinned
    if set(pinned) - set(FAMILIES):
        raise ValueError(f"Unsupported PINNED_RUNS keys: {set(pinned) - set(FAMILIES)}")

    entries, failures = [], []
    for key in FAMILIES:
        outcome, setting, model, band = key
        try:
            folder, files, status, family, skipped = locate_run(root, key, pinned.get(key))
        except ValueError as exc:
            failures.append(f"{outcome}, {setting}, {model}, within {band} km: {exc}")
            continue
        for issue in skipped:
            print(f"Skipped incomplete candidate {issue}")
        relative = f"{family}/{folder.name}"
        record = {
            "outcome": outcome, "care_setting": setting, "model": model, "within_shoreline_km": band,
            "selection": "pinned" if key in pinned else "latest completed",
            "source_run_folder": str(folder.resolve()), "folder_in_zip": relative, **status,
        }
        entries.append((folder, files, record))

    if failures:
        for issue in failures:
            print(issue)
        raise RuntimeError(f"Found {len(entries)} of {len(FAMILIES)} completed runs. See the missing runs above.")

    folder_out = root if destination is None else Path(destination).expanduser()
    folder_out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = folder_out / f"Final_Spyder_Runs_DLNM_XGBoost_{stamp}.zip"
    manifest = StringIO(newline="")
    writer = csv.DictWriter(manifest, fieldnames=list(entries[0][2]))
    writer.writeheader()
    with TemporaryDirectory(dir=folder_out) as tmp:
        staged = Path(tmp) / target.name
        with ZipFile(staged, "w", ZIP_DEFLATED) as bundle:
            for folder, files, record in entries:
                for name in files:
                    bundle.write(folder / name, f"{record['folder_in_zip']}/{name}")
                writer.writerow(record)
            bundle.writestr("Final_Run_Manifest.csv", "\ufeff" + manifest.getvalue())
        with ZipFile(staged) as bundle:
            problem = bundle.testzip()
            if problem:
                raise IOError(f"ZIP integrity check failed for {problem}.")
        staged.replace(target)
    print(f"Packaged {len(entries)} completed runs for the 5, 10 and 20 km shoreline bands.")
    print(f"Upload this ZIP: {target.resolve()}")
    return target


if __name__ == "__main__":
    package_runs(pinned=PINNED_RUNS)
