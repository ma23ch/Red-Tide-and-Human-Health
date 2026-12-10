"""Export 5, 10 and 20 km figures from completed models in the same batch."""

import json

import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from run_models import DISEASE_LABELS, SETTINGS
from shoreline_inputs import BANDS_KM as BANDS


PRIMARY = "negative_binomial_dlnm"
WIND = "wind_modifier_lag0"
BAND_STYLES = {5: ("#ab4b26", "--"), 10: ("#14757b", "-"), 20: ("#584785", "-.")}
CONTRASTS = {"lag0": "Current quarter", "lag1": "Previous quarter", "joint": "Current + previous quarters"}
EXPOSURE_LABEL = r"Quarterly mean of $\log(1 + \mathit{K.\ brevis}\ \mathrm{cells/L})$"


MODEL_STYLES = {
    "seasonal_rate": ("Seasonal rate", "#243845", "D", "--"),
    "baseline": ("Baseline XGBoost", "#874746", "^", "-"),
    "environment": ("Environment", "#58708b", "s", "-"),
    "environment_plus_bloom": ("Environment + bloom", "#087b74", "o", "-"),
}
PREDICT_BAND_STYLES = {5: ("#ad512b", "o"), 10: ("#087b74", "s"), 20: ("#635195", "^")}
DEVIANCE = "mean_poisson_deviance"
ENVIRONMENT = "environment"
BLOOM = "environment_plus_bloom"

def read_dlnm_run(folder, band, disease, setting):
    info = json.loads((folder / "run_settings.json").read_text(encoding="utf-8"))
    expected = {"model": "DLNM", "disease": disease, "setting": setting,
                "profile": "selected_extract", "shoreline_band_km": band, "outcome_years": [2013, 2023]}
    if any(info.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Incompatible DLNM run settings in {folder}.")
    status = pd.read_csv(folder / "model_fit_status.csv").set_index("model")
    if status.reindex([PRIMARY]).status.iloc[0] != "ok":
        raise ValueError(f"The primary DLNM failed in {folder}.")
    curves = pd.read_csv(folder / "rate_ratio_curves.csv")
    models = [PRIMARY]
    if status.reindex([WIND]).status.iloc[0] == "ok":
        models.append(WIND)
    return curves.loc[curves.model.isin(models)], int(status.loc[PRIMARY, "n"])


def plot_curve(ax, rows, color, style, label):
    block = rows.sort_values("bloom_log")
    x, rr, low, high = block[["bloom_log", "rr", "ci95_low", "ci95_high"]].to_numpy().T
    if (len(x) < 2 or not np.isfinite(np.column_stack([x, rr, low, high])).all()
            or np.any(np.diff(x) <= 0) or np.any((low <= 0) | (rr < low) | (high < rr))):
        raise ValueError(f"Incomplete or invalid saved curve for {label}.")
    ax.fill_between(x, low, high, color=color, alpha=0.15, linewidth=0)
    ax.plot(x, rr, color=color, linestyle=style, linewidth=2.2, label=label)


def new_figure(title, subtitle, reference):
    fig = Figure(figsize=(13, 5.25), facecolor="white")
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.077, right=0.98, top=0.74, bottom=0.19, wspace=0.12)
    fig.text(0.055, 0.94, title, fontsize=17, weight="semibold", color="#233844")
    fig.text(0.055, 0.885, subtitle, fontsize=10.5, color="#425966")
    fig.text(0.5, 0.10, EXPOSURE_LABEL, fontsize=11, ha="center")
    fig.text(0.055, 0.042, "Shading shows pointwise 95% confidence intervals.", fontsize=9, color="#425966")
    for ax in axes:
        ax.axhline(1, color="#677982", linewidth=1, linestyle="--", label="_nolegend_")
        if reference is not None:
            ax.axvline(reference, color="#849199", linewidth=0.85, linestyle=":", label="_nolegend_")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y", color="#dfe8eb")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Adjusted rate ratio")
    return fig, axes


def make_bloom_figure(runs, reference, outcome):
    fig, axes = new_figure(f"Bloom exposure and {outcome.lower()}",
                          "Florida Gulf Coast, 2013-2023 | Negative-binomial DLNM | Selected records",
                          reference)
    for ax, (contrast, title) in zip(axes, CONTRASTS.items()):
        for band, (curves, n_rows) in runs.items():
            block = curves.loc[curves.model.eq(PRIMARY) & curves.contrast.eq(contrast)]
            color, style = BAND_STYLES[band]
            subtitle = f"Within {band} km ({n_rows:,} ZIP-quarters)"
            if reference is None:
                subtitle += f", ref. {block.reference_log.iloc[0]:.3g}"
            plot_curve(ax, block, color, style, subtitle)
        ax.set_title(title, loc="left", fontsize=11.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=3, loc="lower left", bbox_to_anchor=(0.055, 0.785),
               frameon=False, borderaxespad=0)
    return fig


def make_wind_figure(runs, reference, outcome):
    fig, axes = new_figure("Wind sensitivity of the current-quarter bloom association",
                          f"{outcome} | Each panel uses its band's wind quartiles", reference)
    for ax, (band, (curves, _)) in zip(axes, runs.items()):
        block = curves.loc[curves.model.eq(WIND) & curves.contrast.eq("lag0")]
        ax.set_title(f"Within {band} km", loc="left", fontsize=11.5)
        if block.empty:
            ax.text(.5, .5, "Wind sensitivity unavailable", transform=ax.transAxes, ha="center")
            continue
        if reference is None:
            ax.axvline(block.reference_log.iloc[0], color="#849199", linewidth=.85, linestyle=":")
        wind_groups = list(block.groupby("onshore_wind_ms"))
        if len(wind_groups) != 2:
            raise ValueError(f"Expected two saved wind curves for the {band} km run.")
        for (speed, rows), (color, style) in zip(wind_groups, (("#14757b", "-"), ("#ab4b26", "--"))):
            plot_curve(ax, rows, color, style, f"{speed:+.2f} m/s")
        ax.legend(title="Onshore wind component", loc="upper left", frameon=False)
    return fig


def read_xgboost_run(folder, band, disease, setting):
    info = json.loads((folder / "run_settings.json").read_text(encoding="utf-8-sig"))
    expected = {"disease": disease, "setting": setting, "model": "XGBoost", "profile": "selected_extract",
                "shoreline_band_km": band, "outcome_years": [2013, 2023],
                "prediction_scope": "retrospective"}
    if any(info.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Incompatible XGBoost run settings in {folder}.")

    status = pd.read_csv(folder / "prediction_status.csv").query("scenario == 'temporal'")
    if len(status) != 1 or status.status.iloc[0] != "ok":
        raise ValueError(f"The temporal holdout fit failed in {folder}.")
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
    if status.test_rows.iloc[0] != n:
        raise ValueError(f"The holdout sample sizes do not reconcile in {folder}.")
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
        color, marker = PREDICT_BAND_STYLES[band]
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
        color, marker = PREDICT_BAND_STYLES[band]
        bins = runs[band][2]
        ax.plot(bins.mean_predicted, bins.mean_observed, color=color, marker=marker,
                label=f"{band} km", linewidth=1.7, markersize=4)
    ax.set(xlim=(0, limit), ylim=(0, limit), xlabel="Mean predicted count", ylabel="Mean observed count")
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    style_axis(ax)


def make_xgboost_figure(runs, outcome, setting):
    fig = Figure(figsize=(13.4, 5.0), facecolor="white")
    axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.12, 1, 1.06]})
    fig.subplots_adjust(left=0.082, right=0.965, top=0.69, bottom=0.20, wspace=0.42)
    fig.text(0.058, 0.935, f"{outcome} across shoreline bands",
             fontsize=17, weight="semibold", color="#1e3441", va="top")
    fig.text(0.058, 0.86,
             f"Florida Gulf Coast | Poisson XGBoost | 2022–2023 retrospective holdout | Selected {setting} records",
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


def export_comparison(disease, setting, model, folders, output):
    outcome = f"{DISEASE_LABELS[disease]} {SETTINGS[setting]}"
    stem = f"{disease}_{setting}_{model}_5km_10km_20km"
    output.mkdir(parents=True, exist_ok=False)
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 9.5, "pdf.fonttype": 42}):
        if model == "XGBoost":
            runs = {band: read_xgboost_run(folders[band], band, disease, setting) for band in BANDS}
            figure = make_xgboost_figure(runs, outcome, setting)
            for suffix in ("png", "pdf"):
                figure.savefig(output / f"{stem}_Comparison.{suffix}", dpi=350)
        else:
            runs = {band: read_dlnm_run(folders[band], band, disease, setting) for band in BANDS}
            refs = [block.reference_log.unique() for block, _ in runs.values()]
            if any(len(ref) != 1 or not np.isfinite(ref[0]) for ref in refs):
                raise ValueError("Each DLNM should use one finite bloom reference.")
            reference = refs[0][0] if np.allclose(refs, refs[0], atol=1.e-10, rtol=0) else None
            figures = [(make_bloom_figure(runs, reference, outcome), "Bloom_Rate_Ratios")]
            if any(block.model.eq(WIND).any() for block, _ in runs.values()):
                figures.append((make_wind_figure(runs, reference, outcome), "Wind_Sensitivity"))
            with PdfPages(output / f"{stem}_Comparison.pdf") as pdf:
                for figure, name in figures:
                    pdf.savefig(figure)
                    figure.savefig(output / f"{stem}_{name}.png", dpi=350)
    print(f"Combined figures: {output}", flush=True)
