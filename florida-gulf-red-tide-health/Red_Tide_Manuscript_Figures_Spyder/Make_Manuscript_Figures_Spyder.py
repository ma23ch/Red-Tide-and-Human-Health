"""Export the four modeled manuscript figures and optional all-outcome panels."""

from contextlib import contextmanager
import csv
from datetime import datetime
from hashlib import sha256
from io import TextIOWrapper
import json
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib as mpl
import pandas as pd

import combined_dlnm_figure as dlnm
import combined_xgboost_figure as xgb


DATA = dlnm.DEFAULT_DATA
MODEL_ROOT = DATA / "ML Models"
# Use None for runs in MODEL_ROOT, or set the full path to the final run ZIP.
RUN_BUNDLE = None
# Choose "both", "manuscript" (respiratory Figures 5–8), or "all_outcomes".
FIGURES = "both"
# Use True for the current respiratory manuscript. False is for review exports.
VERIFY_CURRENT_MANUSCRIPT = True
# Optional exact run selections for a directory input. For a ZIP input,
# the bundled Final_Run_Manifest.csv already specifies the exact folders.
RUN_OVERRIDES = {
    # ("Respiratory", "ED", "XGBoost", 10): "run_selected_extract_shore10km_20261204_161922_735613",
}

GROUPS = dlnm.DISEASES
SETTINGS = ("ED", "IN")
MODELS = ("DLNM", "XGBoost")
BANDS = dlnm.BANDS
CARE = {"ED": "emergency department visits", "IN": "inpatient discharges"}
FIT_COUNTS = {"ED": (6651, 8272, 9794), "IN": (6650, 8264, 9786)}
HOLDOUT_COUNTS = {"ED": (1340, 1667, 1966), "IN": (1339, 1665, 1964)}
BLOOM_CHANGES = {"ED": (1.84, 4.24, 0.03), "IN": (-2.07, 0.25, -0.09)}
FIGURE_NUMBERS = {("ED", "DLNM"): 5, ("ED", "XGBoost"): 6, ("IN", "DLNM"): 7, ("IN", "XGBoost"): 8}
INPUT_NAMES = {
    "DLNM": ("run_settings.json", "model_fit_status.csv", "rate_ratio_curves.csv"),
    "XGBoost": ("run_settings.json", "prediction_status.csv", "heldout_metrics.csv",
                "heldout_calibration.csv", "bloom_added_predictive_value.csv"),
}


@contextmanager
def figure_inputs(root, archive, diseases, overrides):
    if archive is None:
        if not root.is_dir():
            raise FileNotFoundError(f"Set MODEL_ROOT to the folder containing your final model runs. Checked {root}")
        yield root, overrides, {}, f"Local directory {root}"
        return
    if overrides:
        raise ValueError("For a run ZIP, pin the exact folders when creating it. Clear RUN_OVERRIDES here.")
    archive = Path(archive).expanduser().resolve()
    wanted = {(g, s, m, b) for g in diseases for s in SETTINGS for m in MODELS for b in BANDS}
    with ZipFile(archive) as z, TemporaryDirectory() as tmp:
        root = Path(tmp)
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError("The run ZIP contains duplicate file paths.")
        names = set(names)
        with z.open("Final_Run_Manifest.csv") as stream:
            rows = list(csv.DictReader(TextIOWrapper(stream, encoding="utf-8-sig", newline="")))
        paths, original = {}, {}
        for row in rows:
            key = (row["outcome"], row["care_setting"], row["model"], int(row["within_shoreline_km"]))
            if key not in wanted:
                continue
            if key in paths:
                raise ValueError(f"The run ZIP contains two manifest rows for {key}.")
            disease, setting, model, band = key
            family = f"{disease}_{setting}_{model}"
            parent = (family,) if disease == "Respiratory" else ("GI_Neurological_Models", family)
            path = PurePosixPath(row["folder_in_zip"])
            if (path.parts[:-1] != parent or "\\" in path.name or ":" in path.name
                    or not path.name.startswith(f"run_selected_extract_shore{band:02d}km_")):
                raise ValueError(f"The folder listed in the run ZIP does not match {key}: {path}")
            paths[key] = root.joinpath(*path.parts)
            original[key] = row["source_run_folder"]
            paths[key].mkdir(parents=True, exist_ok=False)
            for filename in INPUT_NAMES[model]:
                entry = str(path / filename)
                if entry not in names:
                    raise FileNotFoundError(f"The final run ZIP is missing {entry}.")
                with z.open(entry) as inp, (paths[key] / filename).open("wb") as out:
                    copyfileobj(inp, out)
        missing = wanted - set(paths)
        if missing:
            raise ValueError(f"The final run ZIP is missing manifest entries for {sorted(missing)}.")
        yield root, paths, original, f"Run ZIP {archive}"


def load_results(root, diseases, pins):
    expected = {(g, s, m, b) for g in diseases for s in SETTINGS for m in MODELS for b in BANDS}
    if set(pins) - expected:
        raise ValueError(f"Run overrides do not match this figure set: {set(pins) - expected}")
    results = {}
    for setting in SETTINGS:
        for model in MODELS:
            chosen = {(d, b): path for (d, s, m, b), path in pins.items() if (s, m) == (setting, model)}
            if model == "DLNM":
                runs, reference = dlnm.load_runs(root, setting, chosen, diseases)
            else:
                runs = dlnm.select_runs(root, setting, chosen, model, xgb.read_run, diseases)
                dlnm.check_matching_settings(runs, {
                    "denominator_screen": None, "min_bloom_days": None, "count_basis": None,
                })
                reference = None
            results[setting, model] = runs, reference
    return results


def verify_against_manuscript(results):
    issues = []
    for setting in SETTINGS:
        dl, _ = results[setting, "DLNM"]
        xb, _ = results[setting, "XGBoost"]
        for band, fit_n, eval_n, change in zip(
            BANDS, FIT_COUNTS[setting], HOLDOUT_COUNTS[setting], BLOOM_CHANGES[setting]
        ):
            key = "Respiratory", band
            label = f"Respiratory {setting}, within {band} km"
            if dl[key].bloom_n != fit_n:
                issues.append(f"{label}: fitted DLNM ZIP-quarters {dl[key].bloom_n:,}, manuscript {fit_n:,}.")
            if xb[key].test_n != eval_n:
                issues.append(f"{label}: holdout ZIP-quarters {xb[key].test_n:,}, manuscript {eval_n:,}.")
            if abs(xb[key].bloom_change_pct - change) > .005000001:
                issues.append(f"{label}: XGBoost bloom change {xb[key].bloom_change_pct:+.2f}%, "
                              f"manuscript {change:+.2f}%. {xb[key].folder.name}")
            if xb[key].deviance["seasonal_rate"] >= xb[key].deviance.drop("seasonal_rate").min():
                issues.append(f"{label}: the seasonal-rate benchmark is not the lowest-deviance model.")
    if issues:
        raise ValueError("The selected respiratory fits differ from the current manuscript. "
                         "Select the exact manuscript run folders before exporting.\n" + "\n".join(issues))


def collect_tables(results, original):
    summary, curves, calibration, hashes = [], [], [], []
    for (setting, model), (runs, _) in results.items():
        for (disease, band), run in runs.items():
            key = disease, setting, model, band
            tags = {"outcome": disease, "care_setting": setting, "shoreline_threshold_km": band}
            record = {
                **tags, "model": model, "run_name": run.folder.name,
                "source_folder": original.get(key, str(run.folder)),
                "eligible_zip_quarters": run.settings.get("eligible_rows"),
            }
            if model == "DLNM":
                record.update(fitted_zip_quarters=run.bloom_n, wind_fit_zip_quarters=run.wind_n,
                              bloom_reference=run.reference)
                for lag, values in run.bloom.items():
                    for x, rr, low, high in values:
                        curves.append({**tags, "panel": "A", "contrast": lag, "wind_m_s": None,
                                       "bloom_log": x, "reference_log": run.reference,
                                       "rate_ratio": rr, "ci95_low": low, "ci95_high": high})
                for speed, values in run.wind.items():
                    for x, rr, low, high in values:
                        curves.append({**tags, "panel": "B", "contrast": "lag0", "wind_m_s": speed,
                                       "bloom_log": x, "reference_log": run.reference,
                                       "rate_ratio": rr, "ci95_low": low, "ci95_high": high})
            else:
                record.update(holdout_zip_quarters=run.test_n, bloom_change_percent=run.bloom_change_pct,
                              **{f"mean_deviance_{m}": v for m, v in run.deviance.items()})
                for bin_row in run.calibration[["bin", "n", "mean_observed", "mean_predicted"]].to_dict("records"):
                    calibration.append({**tags, **bin_row})
            summary.append(record)
            for filename in INPUT_NAMES[model]:
                hashes.append({**tags, "model": model, "run_name": run.folder.name, "file": filename,
                               "sha256": sha256((run.folder / filename).read_bytes()).hexdigest()})
    return pd.DataFrame(summary), pd.DataFrame(curves), pd.DataFrame(calibration), pd.DataFrame(hashes)


def table_2(results):
    rows = []
    for s in SETTINGS:
        for b in BANDS:
            d = results[s, "DLNM"][0]["Respiratory", b]
            x = results[s, "XGBoost"][0]["Respiratory", b]
            rows.append({"Care setting": CARE[s], "Within km of shoreline": b,
                         "Fitted DLNM ZIP-quarters": d.bloom_n, "Holdout ZIP-quarters": x.test_n,
                         "Change in mean Poisson deviance (%)": f"{x.bloom_change_pct:+.2f}"})
    return pd.DataFrame(rows)


def captions(entries):
    text = []
    for stem, setting, model, main in entries:
        outcome = "respiratory" if main else "respiratory, gastrointestinal, and neurological"
        start = f"{stem}\n"
        if model == "DLNM":
            title = f"Red tide exposure, wind, and {outcome} {CARE[setting]} along Florida’s Gulf Coast, 2013–2023."
            description = (
                "(A) Adjusted rate ratios for current-quarter, previous-quarter, and joint bloom exposure. "
                "The joint contrast sets both quarters to the same bloom exposure. (B) The current-quarter "
                "association at the band-specific 25th and 75th percentiles of the signed onshore wind "
                "component. The dotted vertical line marks the common reference exposure. The dashed "
                "horizontal line marks a rate ratio of 1. Shading shows pointwise 95% confidence intervals. "
                "Distances are nested shoreline thresholds."
            )
        else:
            title = f"Poisson XGBoost holdout performance for {outcome} {CARE[setting]} along Florida’s Gulf Coast, 2022–2023."
            description = (
                "(A) Mean Poisson deviance for the seasonal-rate benchmark and three XGBoost models. "
                "(B) Paired percent change in mean deviance after adding bloom predictors to the "
                "environmental model. Negative values indicate lower error. (C) Binned mean observed "
                "and predicted counts from the model with bloom. The dashed diagonal indicates perfect "
                "calibration. The holdout included ZIP-quarters in 2022–2023."
            )
        text.append(start + title + "\n" + description)
    return "\n\n".join(text) + "\n"


def export_figures(root, bundle=None, overrides=None, figure_set="both", verify=True, output_dir=None):
    if figure_set not in {"both", "manuscript", "all_outcomes"}:
        raise ValueError('Choose FIGURES = "both", "manuscript", or "all_outcomes".')
    root = Path(root).expanduser().resolve()
    diseases = ("Respiratory",) if figure_set == "manuscript" else GROUPS
    output_dir = Path(output_dir).expanduser() if output_dir is not None else root / "Manuscript_Figures"
    start = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    prefix = "Verified_Manuscript_Figures" if verify else "Review_Figures"
    final = output_dir / f"{prefix}_{start}"
    with figure_inputs(root, bundle, diseases, overrides or {}) as (inputs, pins, original, source):
        results = load_results(inputs, diseases, pins)
        if verify:
            verify_against_manuscript(results)
        summary, curves, calibration, hashes = collect_tables(results, original)
        output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output_dir) as tmp:
            stage = Path(tmp) / final.name
            stage.mkdir()
            entries = []
            sets = []
            if figure_set in {"both", "manuscript"}:
                sets.append(("Main_Figures", ("Respiratory",)))
            if figure_set in {"both", "all_outcomes"}:
                sets.append(("Supplementary_Figures", GROUPS))
            with mpl.rc_context({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                                 "pdf.fonttype": 42, "axes.unicode_minus": True}):
                for folder, labels in sets:
                    main = folder == "Main_Figures"
                    (stage / folder).mkdir()
                    for (setting, model), (runs, reference) in results.items():
                        selected = {key: value for key, value in runs.items() if key[0] in labels}
                        fig = (dlnm.build_figure(selected, reference, labels) if model == "DLNM"
                               else xgb.build_figure(selected, labels))
                        stem = (f"Figure_{FIGURE_NUMBERS[setting, model]:02d}_Respiratory_{setting}_{model}"
                                if main else f"All_Outcomes_{setting}_{model}")
                        fig.savefig(stage / folder / f"{stem}.pdf", facecolor="white")
                        fig.savefig(stage / folder / f"{stem}.png", dpi=600, facecolor="white")
                        fig.clear()
                        entries.append((stem, setting, model, main))
            summary.to_csv(stage / "Figure_Run_Manifest_and_XGBoost_Metrics.csv", index=False, encoding="utf-8-sig")
            curves.to_csv(stage / "DLNM_Figure_Data.csv", index=False, encoding="utf-8-sig")
            calibration.to_csv(stage / "XGBoost_Calibration_Figure_Data.csv", index=False, encoding="utf-8-sig")
            hashes.to_csv(stage / "Run_Input_File_Hashes.csv", index=False, encoding="utf-8-sig")
            table_2(results).to_csv(stage / "Respiratory_Table_2_Values.csv", index=False, encoding="utf-8-sig")
            (stage / "Manuscript_Captions.txt").write_text(captions(entries), encoding="utf-8")
            info = {
                "source": source, "figure_set": figure_set,
                "current_manuscript_Table_2_check": "passed" if verify else "disabled (review only)",
                "figures": len(entries), "matched_runs": len(summary), "shoreline_thresholds_km": BANDS,
                "version_checks": {"pandas": pd.__version__, "matplotlib": mpl.__version__},
            }
            (stage / "Export_Settings.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
            stage.rename(final)
    print(f"Saved {len(entries)} figures from {len(summary)} completed runs to {final}")
    return final


if __name__ == "__main__":
    export_figures(MODEL_ROOT, RUN_BUNDLE, RUN_OVERRIDES, FIGURES, VERIFY_CURRENT_MANUSCRIPT)
