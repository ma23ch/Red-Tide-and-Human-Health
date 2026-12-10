"""Run the selected diagnosis-group analyses and save per-model audits."""

from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import traceback

import pandas as pd

from red_tide_geography import STUDY_SOURCE_ZIP_COUNT
from red_tide_tables import COUNTY, KEY, Y, ZIP, join
from shoreline_inputs import BANDS_KM
from study_panel import NUMERIC_FIELDS, YEARS, StudyInputs, eligible_panel

DISEASE_LABELS = {"GI": "Gastrointestinal", "Neurological": "Neurological"}
SETTINGS = {"ED": "emergency department visits", "IN": "inpatient discharges"}
MODELS = ("DLNM", "XGBoost")
ADJUSTERS = {"ozone_ppb", "pm25_ug_m3", "influenza_pct", "rsv_pct"}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def software_versions():
    versions = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "scipy", "openpyxl", "statsmodels", "patsy",
                    "threadpoolctl", "xgboost-cpu", "xgboost", "matplotlib"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return versions


def run_models(disease, data, action, settings, models, bands, threads=4, min_bloom_days=1,
               dlnm_adjusters=(), write_predictions=False):
    if disease not in DISEASE_LABELS or action not in {"audit", "run"}:
        raise ValueError('Choose GI or Neurological and ACTION = "audit" or "run".')
    for name, values, supported in (
        ("SETTINGS", settings, SETTINGS), ("MODELS", models, MODELS), ("BANDS_KM", bands, BANDS_KM),
        ("DLNM_EXTRA_ADJUSTERS", dlnm_adjusters, ADJUSTERS),
    ):
        if (not values and name != "DLNM_EXTRA_ADJUSTERS") or len(set(values)) != len(values):
            raise ValueError(f"Set {name} to a tuple of distinct supported values.")
        if not set(values).issubset(supported):
            raise ValueError(f"Unsupported {name}. Choose from {sorted(supported)}.")
    if not isinstance(threads, int) or threads < 1 or not isinstance(min_bloom_days, int) or min_bloom_days < 1:
        raise ValueError("THREADS and MIN_BLOOM_DAYS must be positive integers.")
    data = Path(data)
    if not data.is_dir():
        raise FileNotFoundError(f"Set DATA to the Red Tide project data folder. Current path is {data}.")

    inputs = StudyInputs(data)
    root = data / "ML Models" / "GI_Neurological_Models"
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    batch_status = root / f"{disease}_{action}_{stamp}_status.csv"
    records = []
    completed = {}
    versions = software_versions()
    # Reuse one daily-to-quarter exposure calculation across settings and models for each band.
    for band in bands:
        try:
            exposure, label = inputs.daily_exposure(band)
        except (ValueError, OSError) as exc:
            records.append({"disease": disease, "band_km": band, "status": "failed", "detail": str(exc)})
            print(f"{band} km exposure failed. {exc}", flush=True)
            continue
        for setting in settings:
            for model in models:
                out = root / f"{disease}_{setting}_{model}" / f"{action}_selected_extract_shore{band:02d}km_{stamp}"
                out.mkdir(parents=True, exist_ok=False)
                print(f"{disease} {setting} {model}, {band} km. Outputs: {out}", flush=True)
                record = {"disease": disease, "setting": setting, "model": model,
                          "band_km": band, "folder": str(out)}
                try:
                    metadata = analyze(
                        inputs, disease, setting, model, band, out, exposure, label, action,
                        threads, min_bloom_days, tuple(dlnm_adjusters), write_predictions, versions,
                    )
                except Exception as exc:
                    (out / "run_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                    records.append(dict(record, status="failed", detail=str(exc)))
                    print(f"Failed. {exc}", flush=True)
                    continue
                records.append(dict(record, status="ok", eligible_rows=metadata["eligible_rows"]))
                if action == "run":
                    completed.setdefault((setting, model), {})[band] = out

    if action == "run" and set(bands) == set(BANDS_KM):
        for (setting, model), folders in completed.items():
            if set(folders) != set(BANDS_KM):
                continue
            from model_figures import export_comparison
            try:
                folder = root / f"{disease}_{setting}_{model}" / "Combined_Figures" / stamp
                export_comparison(disease, setting, model, folders, folder)
            except Exception as exc:
                records.append({"disease": disease, "setting": setting, "model": model,
                                "status": "figure_failed", "detail": str(exc)})
                print(f"Figure export failed. {exc}", flush=True)

    pd.DataFrame(records).to_csv(batch_status, index=False)
    print(f"Batch status: {batch_status}", flush=True)
    if any(record["status"] != "ok" for record in records):
        raise RuntimeError(f"Some fits or figures did not finish. See {batch_status}.")


def analyze(inputs, disease, setting, model, band, out, exposure, label, action, threads,
            min_bloom_days, adjusters, write_predictions, versions):
    health, audit = inputs.outcome(disease, setting, out)
    write_json(out / "health_aggregation.json", audit)
    panel, joins = inputs.base_panel(band, out)
    panel = inputs.add_environment(panel, joins, exposure, label)
    panel = join(panel, health, KEY, audit["source"], joins)
    pd.DataFrame(joins).to_csv(out / "source_join_audit.csv", index=False)
    if model == "XGBoost" and not inputs.wind_info["usable"]:
        raise ValueError(f"XGBoost needs prepared wind. {inputs.wind_info['detail']}")
    frame, reference = eligible_panel(panel, model, min_bloom_days, adjusters, out)
    metadata = {
        "model": model, "disease": disease, "setting": setting, "profile": "selected_extract",
        "action": action, "shoreline_band_km": band, "outcome_years": list(YEARS),
        "selected_count_column": audit["selected_count_column"], "source": audit["source"],
        "all_patient_counts": audit["all_patient_source"], "reporting": audit["reporting_file"],
        "reporting_basis": audit["reporting_basis"], "count_basis": audit["count_basis"],
        "starting_residence_zips": STUDY_SOURCE_ZIP_COUNT, "source_cohort": str(inputs.cohort_path),
        "denominator_screen": inputs.denominator_screen, "min_bloom_days": min_bloom_days,
        "prepared_wind_input": inputs.wind_info,
        "dlnm_additional_adjusters": list(adjusters) if model == "DLNM" else [],
        "prediction_scope": "retrospective" if model == "XGBoost" else None,
        "holdout_years": [2022, 2023] if model == "XGBoost" else None,
        "eligible_rows": len(frame), "eligible_zips": frame[ZIP].nunique(),
        "eligible_counties": frame[COUNTY].nunique(), "eligible_selected_records": int(frame[Y].sum()),
        "software_versions": versions,
    }
    write_json(out / "run_settings.json", metadata)
    print(f"Eligible ZIP-quarters: {len(frame):,}", flush=True)
    if action == "audit":
        return metadata
    if len(frame) < 50 or frame[Y].sum() <= 0:
        raise ValueError("Insufficient eligible observations or selected records. See quarter_coverage.csv.")
    if model == "DLNM":
        from fit_dlnm import fit_models
        fit_models(frame, reference, out, threads, adjusters)
    else:
        from fit_xgboost import fit_models
        fit_models(frame, out, threads, NUMERIC_FIELDS, write_predictions=write_predictions)
    return metadata
