"""Fit missing respiratory ED Poisson XGBoost runs and combine the figures.

Save beside Respiratory_ED_XGBoost_Poisson_Spyder.py and press F5 in Spyder.
Uses the newest completed selected-extract results at 5, 10, and 20 km.
Each missing band is fitted with the existing model and saved in a new run
folder. The combined figure is then exported as PDF and PNG.
"""

import importlib.util
import json
import os
import sys
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

RUNS = Path(os.environ.get(
    "RED_TIDE_ED_XGBOOST_ROOT",
    Path(os.environ.get("RED_TIDE_DATA_ROOT", Path.home() / "Red Tide" / "Data")) / "ML Models" / "Respiratory_ED_XGBoost",
))
BANDS = (5, 10, 20)

MODEL_STYLES = {
    "seasonal_rate": ("Seasonal rate", "#243845", "D", "--"),
    "baseline": ("Baseline XGBoost", "#874746", "^", "-"),
    "environment": ("Environment", "#58708b", "s", "-"),
    "environment_plus_bloom": ("Environment + bloom", "#087b74", "o", "-"),
}
BAND_STYLES = {5: ("#ad512b", "o"), 10: ("#087b74", "s"), 20: ("#635195", "^")}
DEVIANCE = "mean_poisson_deviance"
ENVIRONMENT = "environment"
BLOOM = "environment_plus_bloom"
INPUTS = ("run_settings.json", "prediction_status.csv", "heldout_metrics.csv",
          "bloom_added_predictive_value.csv", "heldout_calibration.csv")


def find_runs():
    completed = {}
    for band in BANDS:
        pattern = f"run_selected_extract_shore{band:02d}km_*"
        for folder in sorted(RUNS.glob(pattern), reverse=True):
            if not all((folder / name).is_file() for name in INPUTS):
                continue
            status = pd.read_csv(folder / "prediction_status.csv")
            if status.loc[status.scenario.eq("temporal"), "status"].tolist() == ["ok"]:
                completed[band] = folder
                break
    return completed


def fit_bands(bands):
    model_path = Path(__file__).resolve().with_name("Respiratory_ED_XGBoost_Poisson_Spyder.py")
    if not model_path.is_file():
        raise FileNotFoundError(f"Save this launcher in the Code folder beside {model_path.name}.")
    if importlib.util.find_spec("xgboost") is None:
        raise ModuleNotFoundError(f"Fitting requires xgboost in this Spyder interpreter: {sys.executable}")

    spec = importlib.util.spec_from_file_location(model_path.stem, model_path)
    model = importlib.util.module_from_spec(spec)
    code_folder = str(model_path.parent)
    sys.path.insert(0, code_folder)
    try:
        spec.loader.exec_module(model)
        if (model.SETTING, model.MODEL, model.PROFILE) != ("ED", "XGBoost", "selected_extract"):
            raise ValueError(f"Expected the selected-extract ED XGBoost model in {model_path}.")
        if (model.START_OUTCOME_YEAR, model.END_OUTCOME_YEAR) != (2013, 2023):
            raise ValueError(f"Set the outcome years to 2013 and 2023 in {model_path}.")
        model_run_root = Path(model.RESULTS) / "Respiratory_ED_XGBoost"
        if model_run_root.resolve() != RUNS.resolve():
            raise ValueError(f"The model writes to {model_run_root}, but the exporter reads {RUNS}.")
        model.ACTION = "run"
        for band in bands:
            print(f"Fitting ED XGBoost for {band} km using {model_path.name}", flush=True)
            model.SHORELINE_BAND_KM = band
            model.main()
    finally:
        sys.path.remove(code_folder)


def read_run(folder, band):
    info = json.loads((folder / "run_settings.json").read_text(encoding="utf-8-sig"))
    expected = {"setting": "ED", "model": "XGBoost", "profile": "selected_extract",
                "shoreline_band_km": band, "outcome_years": [2013, 2023],
                "prediction_scope": "retrospective"}
    if any(info.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Incompatible XGBoost run settings in {folder}.")

    metrics = pd.read_csv(folder / "heldout_metrics.csv")
    temporal = metrics.loc[metrics.scenario.eq("temporal")]
    if set(temporal.year.dropna()) != {2022, 2023}:
        raise ValueError(f"Expected a 2022-2023 temporal holdout in {folder}.")
    pooled = temporal.loc[temporal.year.isna()]
    if "coastal_zone" in pooled:
        pooled = pooled.loc[pooled.coastal_zone.isna()]
    pooled = pooled.set_index("model")
    if not pooled.index.is_unique or not set(MODEL_STYLES).issubset(pooled.index):
        raise ValueError(f"Expected one pooled holdout estimate per model in {folder}.")
    pooled = pooled.loc[list(MODEL_STYLES)]
    if (pooled.n.nunique() != 1 or not np.isfinite(pooled[["n", DEVIANCE]]).all(axis=None)
            or pooled.n.iloc[0] <= 0 or pooled[DEVIANCE].lt(0).any()):
        raise ValueError(f"Invalid or inconsistent holdout metrics in {folder}.")
    n = int(pooled.n.iloc[0])
    before, after = pooled.loc[[ENVIRONMENT, BLOOM], DEVIANCE]
    paired = pd.read_csv(folder / "bloom_added_predictive_value.csv").query("scenario == 'temporal'")
    if (len(paired) != 1 or paired.identical_test_rows.iat[0] != n or before <= 0
            or not np.isclose(after - before, paired.deviance_difference.iat[0])):
        raise ValueError(f"The bloom comparison does not reconcile to the paired holdout in {folder}.")

    calibration = pd.read_csv(folder / "heldout_calibration.csv")
    calibration = calibration.loc[calibration.scenario.eq("temporal") & calibration.model.eq(BLOOM)]
    counts = calibration[["mean_predicted", "mean_observed"]]
    if (len(calibration) < 2 or calibration.n.sum() != n or not np.isfinite(counts).all(axis=None)
            or counts.lt(0).any(axis=None)):
        raise ValueError(f"Invalid held-out calibration bins in {folder}.")
    print(f"ED, {band} km: {folder}", flush=True)
    return pooled[DEVIANCE], 100 * (after - before) / before, calibration.sort_values("bin"), n


def style_axis(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#a1adb3")
    ax.grid(axis=grid, color="#e1e8eb", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, color="#849299")


def plot_deviance(ax, runs):
    for model, (label, color, marker, linestyle) in MODEL_STYLES.items():
        y = [runs[band][0].at[model] for band in BANDS]
        ax.plot(range(len(BANDS)), y, label=label, color=color, marker=marker,
                linestyle=linestyle, linewidth=2, markersize=5)
    ax.set_xticks(range(len(BANDS)), [f"{band} km\n(n={runs[band][3]:,})" for band in BANDS])
    ax.set(xlim=(-0.23, len(BANDS) - 0.77), ylabel="Mean Poisson deviance")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    style_axis(ax)


def plot_bloom_change(ax, runs, scale):
    for index, band in enumerate(BANDS):
        change = runs[band][1]
        color, marker = BAND_STYLES[band]
        ax.hlines(index, 0, change, color=color, linewidth=2.6, zorder=2)
        ax.scatter(change, index, color=color, marker=marker, s=40, zorder=3)
        ax.annotate(f"{change:+.2f}%", (change, index), (0, 10),
                    textcoords="offset points", ha="center", fontsize=9, color="#263b47")
    ax.axvline(0, color="#73828b", linestyle="--", linewidth=1.1)
    ax.set_yticks(range(len(BANDS)), [f"{band} km" for band in BANDS])
    ax.set(ylim=(2.55, -0.6), xlim=(-scale, scale), xlabel="Change in mean Poisson deviance (%)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    style_axis(ax, grid="x")


def plot_calibration(ax, runs):
    limit = max(runs[band][2][["mean_predicted", "mean_observed"]].to_numpy().max()
                for band in BANDS) * 1.05
    ax.plot([0, limit], [0, limit], color="#73828b", linestyle="--", linewidth=1, label="Ideal")
    for band in BANDS:
        color, marker = BAND_STYLES[band]
        bins = runs[band][2]
        ax.plot(bins.mean_predicted, bins.mean_observed, color=color, marker=marker,
                label=f"{band} km", linewidth=1.7, markersize=4)
    ax.set(xlim=(0, limit), ylim=(0, limit), xlabel="Mean predicted count", ylabel="Mean observed count")
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    style_axis(ax)


def make_figure(runs):
    fig = Figure(figsize=(13.4, 5.0), facecolor="white")
    axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.12, 1, 1.06]})
    fig.subplots_adjust(left=0.082, right=0.965, top=0.69, bottom=0.20, wspace=0.42)
    fig.text(0.058, 0.935, "Respiratory emergency department visits across shoreline bands",
             fontsize=17, weight="semibold", color="#1e3441", va="top")
    fig.text(0.058, 0.86,
             "Florida Gulf Coast  |  Poisson XGBoost  |  2022–2023 retrospective holdout  |  Selected ED records per ZIP-quarter",
             fontsize=10.5, color="#405866", va="top")
    scale = max(abs(result[1]) for result in runs.values()) * 1.30 + 0.12
    plot_deviance(axes[0], runs)
    plot_bloom_change(axes[1], runs, scale)
    plot_calibration(axes[2], runs)
    headings = ("Prediction error", "Change after adding bloom", "Calibration with bloom")
    for label, ax in zip(headings, axes):
        pos = ax.get_position(original=True)
        fig.text(pos.x0, pos.y1 + 0.023, label, weight="semibold",
                 fontsize=11, color="#405866", va="bottom")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.072, 0.817),
               frameon=False, ncols=4, fontsize=9, columnspacing=1.25)
    axes[2].legend(loc="upper left", frameon=False, fontsize=8.5, ncols=2, columnspacing=0.8)
    fig.text(0.058, 0.052,
             "Lower deviance indicates better predictions. Percent changes use paired holdout predictions. "
             "Holdout samples vary by shoreline band.", fontsize=9, color="#405866")
    return fig


def main():
    completed = find_runs()
    missing = [band for band in BANDS if band not in completed]
    if missing:
        fit_bands(missing)
        completed = find_runs()
    missing = [f"{band} km" for band in BANDS if band not in completed]
    if missing:
        raise FileNotFoundError(f"Completed holdout outputs still missing for {', '.join(missing)} under {RUNS}.")
    data = {band: read_run(completed[band], band) for band in BANDS}
    output = RUNS / "Combined_Figures"
    output.mkdir(exist_ok=True)
    output_stem = "Respiratory_ED_XGBoost_5km_10km_20km_Comparison"
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 9.5, "pdf.fonttype": 42}):
        fig = make_figure(data)
        for extension in ("pdf", "png"):
            path = output / f"{output_stem}.{extension}"
            fig.savefig(path, dpi=350)
            print(path, flush=True)


if __name__ == "__main__":
    main()
