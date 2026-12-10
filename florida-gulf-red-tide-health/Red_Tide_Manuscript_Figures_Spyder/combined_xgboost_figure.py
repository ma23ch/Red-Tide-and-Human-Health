"""Combine existing ED Poisson XGBoost holdout plots across three disease groups."""

from dataclasses import dataclass
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from combined_dlnm_figure import BANDS, DISEASES, LABELS


MODELS = {
    "seasonal_rate": ("Seasonal rate", "#263842", "D", "--"),
    "baseline": ("Baseline XGBoost", "#984c46", "^", "-"),
    "environment": ("Environment", "#566d88", "s", "-"),
    "environment_plus_bloom": ("Environment + bloom", "#126f67", "o", "-"),
}
BAND_STYLES = {5: ("#a94722", "o", "--"), 10: ("#14696f", "s", "-"), 20: ("#574887", "^", "-.")}
ENVIRONMENT = "environment"
BLOOM = "environment_plus_bloom"
DEVIANCE = "mean_poisson_deviance"
PREDICTED, OBSERVED = "mean_predicted", "mean_observed"


@dataclass
class HoldoutRun:
    folder: Path
    settings: dict
    deviance: pd.Series
    bloom_change_pct: float
    calibration: pd.DataFrame
    test_n: int


def read_run(folder, disease, setting, band):
    settings = json.loads((folder / "run_settings.json").read_text(encoding="utf-8-sig"))
    expected = {
        "model": "XGBoost", "setting": setting, "profile": "selected_extract",
        "shoreline_band_km": band, "outcome_years": [2013, 2023],
        "prediction_scope": "retrospective",
    }
    reported = settings.get("disease")
    if reported is None and disease == "Respiratory" and folder.parent.name == f"Respiratory_{setting}_XGBoost":
        reported = "Respiratory"
    if (any(settings.get(key) != value for key, value in expected.items())
            or settings.get("action", "run") != "run" or reported != disease
            or settings.get("holdout_years", [2022, 2023]) != [2022, 2023]):
        raise ValueError("The run settings do not match the requested disease, setting, distance and holdout.")

    status = pd.read_csv(folder / "prediction_status.csv").query("scenario == 'temporal'")
    if len(status) != 1 or status.status.iat[0] != "ok":
        raise ValueError("The temporal holdout fit is incomplete.")
    temporal = pd.read_csv(folder / "heldout_metrics.csv").query("scenario == 'temporal'")
    if set(temporal.year.dropna()) != {2022, 2023}:
        raise ValueError("Expected saved performance estimates for the 2022–2023 holdout.")
    pooled = temporal.loc[temporal.year.isna()]
    if "coastal_zone" in pooled:
        pooled = pooled.loc[pooled.coastal_zone.isna()]
    pooled = pooled.set_index("model", verify_integrity=True)
    if not set(MODELS).issubset(pooled.index):
        raise ValueError("The pooled holdout metrics must include all four models.")
    pooled = pooled.loc[list(MODELS)]
    sample_n = pooled.n.iat[0]
    if (not np.isfinite(pooled[["n", DEVIANCE]]).all(axis=None) or sample_n <= 0
            or sample_n % 1 or pooled.n.nunique() != 1 or status.test_rows.iat[0] != sample_n
            or pooled[DEVIANCE].lt(0).any()):
        raise ValueError("Invalid pooled holdout estimates or unequal sample sizes.")
    before, after = pooled.loc[[ENVIRONMENT, BLOOM], DEVIANCE]
    paired = pd.read_csv(folder / "bloom_added_predictive_value.csv").query("scenario == 'temporal'")
    if (len(paired) != 1 or paired.identical_test_rows.iat[0] != sample_n or before <= 0
            or not np.isclose(paired.deviance_difference.iat[0], after - before)):
        raise ValueError("The bloom comparison does not reconcile to the paired holdout.")

    calibration = pd.read_csv(folder / "heldout_calibration.csv")
    calibration = calibration.loc[
        calibration.scenario.eq("temporal") & calibration.model.eq(BLOOM)
    ].sort_values("bin")
    fields = ["bin", "n", PREDICTED, OBSERVED]
    if (len(calibration) < 2 or not np.isfinite(calibration[fields]).all(axis=None)
            or calibration.bin.duplicated().any() or calibration.n.le(0).any()
            or calibration.n.mod(1).ne(0).any() or calibration.n.sum() != sample_n
            or calibration[[PREDICTED, OBSERVED]].lt(0).any(axis=None)):
        raise ValueError("The saved calibration bins are invalid or use a different sample.")
    return HoldoutRun(folder, settings, pooled[DEVIANCE], float(100 * (after - before) / before),
                      calibration, int(sample_n))


def legend(fig, y, entries):
    handles = [Line2D([], [], color=color, marker=marker, linestyle=linestyle,
                      linewidth=1.35, markersize=3.3) for _, color, marker, linestyle in entries]
    fig.legend(handles, [label for label, *_ in entries], loc="center right", bbox_to_anchor=(.972, y),
               fontsize=7.8, ncol=len(entries), frameon=False, handlelength=2.35, columnspacing=1.1,
               borderaxespad=0)


def plot_deviance(ax, runs, limits, show_counts=False):
    x = range(len(BANDS))
    for model, (_, color, marker, style) in MODELS.items():
        y = [runs[band].deviance[model] for band in BANDS]
        ax.plot(x, y, color=color, marker=marker, linestyle=style, linewidth=1.45, markersize=3.7)
    labels = [f"{band} km" for band in BANDS]
    if show_counts:
        labels = [f"{label}\n(n={runs[band].test_n:,})" for band, label in zip(BANDS, labels)]
    ax.set_xticks(range(len(BANDS)), labels)
    ax.set(xlim=(-.22, len(BANDS)-.78), ylim=limits)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))


def plot_change(ax, runs, max_change):
    ax.axvline(0, color="#65737f", linestyle="--", linewidth=.85)
    for index, band in enumerate(BANDS):
        change = runs[band].bloom_change_pct
        color, marker, _ = BAND_STYLES[band]
        ax.hlines(index, 0, change, color=color, linewidth=2.2)
        ax.plot(change, index, color=color, marker=marker, markersize=4.2)
        ax.annotate(f"{change:+.2f}%".replace("-", "−"), (change, index),
                    xytext=(0, 7), textcoords="offset points", ha="center", va="bottom",
                    fontsize=7.2, color="#263842",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.1})
    ax.set_yticks(list(range(len(BANDS))), [f"{band} km" for band in BANDS])
    ax.set(xlim=(-max_change, max_change), ylim=(2.48, -.56))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))


def plot_calibration(ax, runs, maximum):
    ax.plot([0, maximum], [0, maximum], color="#65737f", linestyle="--", linewidth=.85)
    for band in BANDS:
        color, marker, style = BAND_STYLES[band]
        bins = runs[band].calibration
        ax.plot(bins[PREDICTED], bins[OBSERVED], color=color, marker=marker, linestyle=style,
                linewidth=1.4, markersize=3.4)
    ax.set(xlim=(0, maximum), ylim=(0, maximum))
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))


def build_figure(runs, diseases=DISEASES):
    single = len(diseases) == 1
    fig = Figure(figsize=(7.4, 3.15 if single else 7.0), facecolor="white")
    grid = fig.add_gridspec(len(diseases), 3, left=.10 if single else .234, right=.978,
                           top=.748 if single else .842, bottom=.195 if single else .077,
                           wspace=.42, hspace=.29)
    axes = grid.subplots(squeeze=False)
    legend(fig, .955 if single else .971, list(MODELS.values()))
    legend(fig, .882 if single else .927, [("Ideal calibration", "#65737f", None, "--"),
                       *[(f"Within {band} km", *style) for band, style in BAND_STYLES.items()]])

    for col, title in enumerate(("A  Prediction error", "B  Change after adding bloom", "C  Calibration with bloom")):
        position = axes[0, col].get_position()
        fig.text((position.x0 + position.x1)/2, .805 if single else .871, title, fontsize=8.0, fontweight="bold", ha="center",
                 color="#263842")
    max_deviance = max(run.deviance.max() for run in runs.values())
    max_change = 1.41 * max(abs(run.bloom_change_pct) for run in runs.values()) + .35
    max_count = 1.055 * max(run.calibration[[PREDICTED, OBSERVED]].to_numpy().max() for run in runs.values())
    max_deviance = max(1, max_deviance * 1.08)
    max_count = max(1, max_count)

    for row, disease in enumerate(diseases):
        prediction, change, calibration = axes[row]
        pos = prediction.get_position()
        if not single:
            fig.text(.041, (pos.y0 + pos.y1)/2, LABELS[disease], fontsize=8.4, fontweight="bold",
                     va="center", color="#263842")
        blocks = {band: runs[disease, band] for band in BANDS}
        plot_deviance(prediction, blocks, (0, max_deviance), show_counts=single)
        plot_change(change, blocks, max_change)
        plot_calibration(calibration, blocks, max_count)
        for col, ax in enumerate(axes[row]):
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_linewidth(.65)
            ax.spines[["left", "bottom"]].set_color("#788189")
            ax.tick_params(labelsize=7.35, length=2.6, width=.65, pad=2.4)
            ax.grid(axis="x" if col == 1 else "y", color="#e0e6ea", linewidth=.65)
            ax.set_axisbelow(True)
            if row < len(diseases) - 1:
                ax.tick_params(labelbottom=False)

    fig.text(.020 if single else .014, .47 if single else .46, "Mean Poisson deviance",
             fontsize=8.1, rotation=90, ha="center", va="center")
    axes[len(diseases)//2, 2].set_ylabel("Mean observed count", fontsize=8.0, labelpad=2)
    if not single:
        axes[-1, 0].set_xlabel("Shoreline band", fontsize=7.9, labelpad=4)
    axes[-1, 1].set_xlabel("Change in deviance (%)", fontsize=7.9, labelpad=4)
    axes[-1, 2].set_xlabel("Mean predicted count", fontsize=7.9, labelpad=4)
    return fig


