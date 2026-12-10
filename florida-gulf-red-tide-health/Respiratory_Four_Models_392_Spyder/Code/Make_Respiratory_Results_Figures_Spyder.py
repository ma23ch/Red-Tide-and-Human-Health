"""Export respiratory study figures from completed DLNM and XGBoost runs.

Open this file in Spyder and press F5 after fitting the models. Select the
shoreline band and health profile below, or set RUN_FOLDER to one run.
Figures are written to the Figures subfolder of each selected run.
"""

import json
import os
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, LogFormatter, MaxNLocator, NullLocator
import numpy as np
import pandas as pd

DATA = Path(os.environ.get(
    "RED_TIDE_DATA_ROOT",
    (Path.home() / "Red Tide" / "Data"),
))
RESULTS = DATA / "ML Models"
SHORELINE_BAND_KM = 20  # Set a single distance to export one band.
PROFILE = "selected_extract"  # Use "principal" for completed principal-diagnosis model runs.
RUN_FOLDER = None  # Optional full path to one run_... folder instead of scanning RESULTS.

SETTINGS = {"ED": "emergency department visits", "IN": "inpatient discharges"}
MODELS = {
    "seasonal_rate": "Seasonal rate",
    "baseline": "Calendar and\ndemographics",
    "environment": "Environment",
    "environment_plus_bloom": "Environment\n+ bloom",
}
COLORS = ("#40566c", "#65849c", "#247e85", "#a34f30")
PRIMARY = "negative_binomial_dlnm"
WIND_MODIFIER = "wind_modifier_lag0"
EXPOSURE_LABEL = r"Quarterly mean of $\log(1 + K.\ brevis\ \mathrm{cells/L})$"


def read_table(folder, name, columns):
    source = folder / name
    if not source.is_file():
        raise FileNotFoundError(f"{name} was not produced. Check the fitting output in {folder}.")
    frame = pd.read_csv(source)
    missing = set(columns) - set(frame.columns)
    if missing or frame.empty:
        raise ValueError(f"Missing required columns or data in {source}.")
    return frame


def export(fig, folder, name):
    output = folder / "Figures"
    output.mkdir(exist_ok=True)
    for extension in ("pdf", "png"):
        path = output / f"{name}.{extension}"
        fig.savefig(path, dpi=350, bbox_inches="tight", facecolor="white")
        print(path, flush=True)


def add_grid(axis):
    axis.grid(axis="y", color="#d8e1e6", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines[["right", "top"]].set_visible(False)


def plot_curve(axis, block, color, label=None):
    block = block.sort_values("bloom_log")
    x = block.bloom_log.to_numpy(dtype=float)
    y = block.rr.to_numpy(dtype=float)
    lower = block.ci95_low.to_numpy(dtype=float)
    upper = block.ci95_high.to_numpy(dtype=float)
    valid = np.isfinite(np.column_stack((x, y, lower, upper))).all(axis=1)
    if not valid.all() or len(x) < 2 or np.any(np.diff(x) <= 0) or np.any(
            (lower <= 0) | (y < lower) | (upper < y)):
        raise ValueError("A rate-ratio curve has incomplete or invalid estimates. Check rate_ratio_curves.csv.")
    axis.fill_between(x, lower, upper, color=color, alpha=0.17, linewidth=0)
    axis.plot(x, y, color=color, linewidth=2.2, label=label)


def format_rr(axis, reference):
    axis.axhline(1, color="#526572", linestyle="--", linewidth=1)
    axis.axvline(reference, color="#849199", linestyle=":", linewidth=1)
    axis.set_yscale("log")
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axis.yaxis.set_minor_formatter(LogFormatter())
    add_grid(axis)


def format_close_rr_ticks(axis):
    lower, upper = axis.get_ylim()
    if upper / lower <= 3:
        ticks = MaxNLocator(nbins=6).tick_values(lower, upper)
        axis.yaxis.set_major_locator(FixedLocator(ticks[(ticks >= lower) & (ticks <= upper)]))
        axis.yaxis.set_minor_locator(NullLocator())


def reference_value(block):
    values = block.reference_log.unique()
    if len(values) != 1 or not np.isfinite(values[0]):
        raise ValueError("The plotted contrasts need one finite bloom reference concentration.")
    return values[0]


def dlnm_figures(folder, subtitle):
    status = read_table(folder, "model_fit_status.csv", ("model", "status"))
    if not status.loc[status.model.eq(PRIMARY), "status"].tolist() == ["ok"]:
        raise ValueError("Primary DLNM was unsuccessful. See model_fit_status.csv.")
    raw = read_table(folder, "rate_ratio_curves.csv", (
        "model", "contrast", "bloom_log", "reference_log", "rr", "ci95_low",
        "ci95_high", "onshore_wind_ms",
    ))
    primary = raw.loc[raw.model.eq(PRIMARY)]
    reference = reference_value(primary)
    fig = Figure(figsize=(13.5, 4.8), layout="constrained")
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    for axis, (key, heading) in zip(axes, (
        ("lag0", "Current quarter"), ("lag1", "Previous quarter"), ("joint", "Both quarters"),
    )):
        plot_curve(axis, primary.loc[primary.contrast.eq(key)], COLORS[2])
        format_rr(axis, reference)
        axis.set_title(heading, loc="left")
    format_close_rr_ticks(axes[0])
    axes[0].set_ylabel("Rate ratio")
    fig.supxlabel(EXPOSURE_LABEL)
    fig.suptitle(f"Bloom exposure and respiratory {subtitle}\n"
                 "Negative-binomial DLNM with 95% confidence intervals", x=0.02, ha="left")
    export(fig, folder, "DLNM_Bloom_Rate_Ratios")

    if status.loc[status.model.eq(WIND_MODIFIER), "status"].tolist() == ["ok"]:
        block = raw.loc[raw.model.eq(WIND_MODIFIER) & raw.contrast.eq("lag0")]
        if block.onshore_wind_ms.nunique() != 2 or not np.isfinite(block.onshore_wind_ms).all():
            raise ValueError("Expected two finite onshore-wind levels. Check rate_ratio_curves.csv.")
        fig = Figure(figsize=(7.8, 5.0), layout="constrained")
        axis = fig.subplots()
        for (speed, line), color in zip(block.groupby("onshore_wind_ms"), (COLORS[2], COLORS[3])):
            plot_curve(axis, line, color, f"{speed:.2f} m/s")
        format_rr(axis, reference_value(block))
        axis.set_xlabel(EXPOSURE_LABEL)
        axis.set_ylabel("Rate ratio")
        format_close_rr_ticks(axis)
        axis.legend(title="Onshore wind component", frameon=False, loc="best")
        fig.suptitle(f"Bloom and wind sensitivity for respiratory {subtitle}\n"
                     "Current quarter with 95% confidence intervals", x=0.02, ha="left")
        export(fig, folder, "DLNM_Onshore_Wind_Sensitivity")


def xgboost_figure(folder, subtitle):
    status = read_table(folder, "prediction_status.csv", ("scenario", "status"))
    if not status.loc[status.scenario.eq("temporal"), "status"].tolist() == ["ok"]:
        raise ValueError("Temporal holdout was unsuccessful. See prediction_status.csv.")
    raw = read_table(folder, "heldout_metrics.csv", ("scenario", "model", "mean_poisson_deviance", "n"))
    pooled = raw.loc[raw.scenario.eq("temporal")]
    for stratifier in ("year", "coastal_zone"):
        if stratifier in pooled:
            pooled = pooled.loc[pooled[stratifier].isna()]
    if pooled.model.duplicated().any() or set(pooled.model) != set(MODELS):
        raise ValueError("Expected one pooled temporal score for each model in heldout_metrics.csv.")
    comparison = pooled.set_index("model").loc[list(MODELS)]
    values = comparison.mean_poisson_deviance.to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0) or comparison.n.nunique() != 1:
        raise ValueError("The holdout scores are invalid or have different ZIP-quarter counts.")

    raw = read_table(folder, "heldout_calibration.csv", (
        "scenario", "model", "bin", "mean_observed", "mean_predicted",
    ))
    calibration = raw.loc[raw.scenario.eq("temporal")]
    fig = Figure(figsize=(11.5, 5.1), layout="constrained")
    bars, curve = fig.subplots(1, 2)
    labels = MODELS.copy()
    encoding_file = folder / "baseline_encoding.json"
    if encoding_file.is_file():
        encoding = json.loads(encoding_file.read_text(encoding="utf-8"))
        if not any(field.startswith("pct_") for field in encoding["columns_in_order"]):
            labels["baseline"] = "Calendar baseline"
    bars.bar(list(labels.values()), values, color=COLORS, width=0.72)
    bars.set_title("A  Prediction error", loc="left")
    bars.set_ylabel("Mean Poisson deviance (lower is better)")
    add_grid(bars)

    paired_models = ("environment", "environment_plus_bloom")
    for name in paired_models:
        block = calibration.loc[calibration.model.eq(name)].sort_values("bin")
        means = block[["mean_predicted", "mean_observed"]].to_numpy(dtype=float)
        if block.empty or not np.isfinite(means).all() or np.any(means < 0):
            raise ValueError(f"Missing or invalid {name} calibration in heldout_calibration.csv.")
        color = COLORS[list(MODELS).index(name)]
        curve.plot(*means.T, color=color, marker="o", markersize=4.2,
                   linewidth=1.5, label=MODELS[name].replace("\n", " "))
    limit = max(curve.get_xlim()[1], curve.get_ylim()[1])
    curve.plot([0, limit], [0, limit], color="#526572", linestyle="--", linewidth=1)
    curve.set(xlim=(0, limit), ylim=(0, limit),
              xlabel="Mean predicted count", ylabel="Mean observed count")
    curve.set_title("B  Calibration by prediction bin", loc="left")
    curve.legend(frameon=False, loc="upper left")
    add_grid(curve)
    fig.suptitle(f"Prediction of respiratory {subtitle}\n"
                 f"2022–2023 holdout · {int(comparison.n.iloc[0]):,} ZIP-quarters", x=0.02, ha="left")
    export(fig, folder, "XGBoost_Holdout_Performance")


def make_figures(folder):
    settings_file = folder / "run_settings.json"
    if not settings_file.is_file():
        raise FileNotFoundError("Missing run_settings.json. Check the latest model run in Spyder.")
    settings = json.loads(settings_file.read_text(encoding="utf-8"))
    setting, model = settings["setting"], settings["model"]
    band = settings["shoreline_band_km"]
    profile = settings["profile"]
    scope = f"{band} km shoreline band" if band is not None else "ZIP-centroid exposure"
    definition = {"selected_extract": "selected-record outcome", "principal": "principal-diagnosis outcome"}[profile]
    subtitle = f"{SETTINGS[setting]}\n{scope} · {definition}"
    if model == "DLNM":
        dlnm_figures(folder, subtitle)
    elif model == "XGBoost":
        xgboost_figure(folder, subtitle)
    else:
        raise ValueError(f"Unrecognized model family {model}.")


def main():
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.titlesize": 13, "figure.titlesize": 15,
                         "axes.labelsize": 11, "pdf.fonttype": 42}):
        if RUN_FOLDER is not None:
            make_figures(Path(RUN_FOLDER))
            return
        if not RESULTS.is_dir():
            raise FileNotFoundError(f"Set DATA to the project data folder. Missing results folder {RESULTS}.")
        bands = (SHORELINE_BAND_KM,) if isinstance(SHORELINE_BAND_KM, int) else SHORELINE_BAND_KM
        if not bands or any(band not in (5, 10, 20) for band in bands) or PROFILE not in (
            "selected_extract", "principal"
        ):
            raise ValueError("Choose supported shoreline bands and a health profile.")
        completed = 0
        failed = []
        for band in bands:
            pattern = f"run_{PROFILE}_shore{band:02d}km_*"
            for setting in SETTINGS:
                for model in ("DLNM", "XGBoost"):
                    root = RESULTS / f"Respiratory_{setting}_{model}"
                    runs = sorted(folder for folder in root.glob(pattern) if folder.is_dir())
                    if not runs:
                        print(f"No matching fitted {band} km run in {root}", flush=True)
                        continue
                    try:
                        make_figures(runs[-1])
                        completed += 1
                    except (OSError, ValueError, KeyError) as error:
                        failed.append(f"{runs[-1]} — {error}")
        if not completed or failed:
            detail = "\n".join(failed) or "Fit a model with ACTION = run or point RUN_FOLDER to a completed run."
            raise SystemExit(f"Figure export completed for {completed} model runs.\n{detail}")


if __name__ == "__main__":
    main()
