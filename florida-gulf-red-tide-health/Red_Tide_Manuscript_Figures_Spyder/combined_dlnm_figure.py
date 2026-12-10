"""Plot existing disease-specific DLNM fits with matched axes and run provenance."""

from dataclasses import dataclass
import json
import os
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter, MaxNLocator, MultipleLocator
import numpy as np
import pandas as pd


DEFAULT_DATA = Path(os.environ.get(
    "RED_TIDE_DATA_ROOT",
    (Path.home() / "Red Tide" / "Data"),
))
DISEASES = ("Respiratory", "GI", "Neurological")
LABELS = {"Respiratory": "Respiratory", "GI": "Gastrointestinal", "Neurological": "Neurological"}
BANDS = (5, 10, 20)
BAND_STYLES = {5: ("#a94722", "--"), 10: ("#14696f", "-"), 20: ("#574887", "-.")}
WIND_STYLES = (("#14696f", "-"), ("#a94722", "--"))
LAGS = {"lag0": "Current quarter", "lag1": "Previous quarter", "joint": "Current + previous quarters"}
PRIMARY = "negative_binomial_dlnm"
WIND = "wind_modifier_lag0"
PANEL_LEFT, PANEL_RIGHT = .242, .983
CURVE_FIELDS = ["bloom_log", "rr", "ci95_low", "ci95_high"]
X_LABEL = r"Quarterly mean of $\log(1 + \mathit{K.\ brevis}\ \mathrm{cells/L})$"


@dataclass
class ModelRun:
    folder: Path
    settings: dict
    bloom: dict
    wind: dict
    reference: float
    bloom_n: int
    wind_n: int


def validated_curve(rows, reference, description):
    values = rows.sort_values("bloom_log")[CURVE_FIELDS].to_numpy(dtype=float)
    x, rr, low, high = values.T
    if (len(x) < 2 or not np.isfinite(values).all() or (np.diff(x) <= 0).any()
            or (low <= 0).any() or (low > rr).any() or (rr > high).any()):
        raise ValueError(f"Invalid or incomplete rate-ratio curve in {description}.")
    at_reference = np.isclose(x, reference, atol=1e-9, rtol=0)
    if at_reference.sum() != 1 or not np.allclose(values[at_reference, 1:], 1, atol=1e-8, rtol=0):
        raise ValueError(f"The saved reference is not anchored at RR = 1 in {description}.")
    return values


def read_run(folder, disease, setting, band):
    settings = json.loads((folder / "run_settings.json").read_text(encoding="utf-8-sig"))
    expected = {
        "model": "DLNM", "setting": setting, "profile": "selected_extract",
        "shoreline_band_km": band, "outcome_years": [2013, 2023],
    }
    # The older respiratory scripts identify the outcome in the folder name.
    reported_disease = settings.get("disease")
    if disease == "Respiratory" and reported_disease is None:
        reported_disease = disease if folder.parent.name == f"Respiratory_{setting}_DLNM" else None
    if (any(settings.get(key) != value for key, value in expected.items())
            or settings.get("action", "run") != "run" or reported_disease != disease):
        raise ValueError("Run settings do not match the requested disease, setting and shoreline distance.")

    status = pd.read_csv(folder / "model_fit_status.csv").set_index("model", verify_integrity=True)
    if not {PRIMARY, WIND}.issubset(status.index) or not status.loc[[PRIMARY, WIND], "status"].eq("ok").all():
        raise ValueError("The primary DLNM and wind sensitivity fit must both be complete.")
    fit_n = status.loc[[PRIMARY, WIND], "n"].to_numpy(dtype=float)
    if not np.isfinite(fit_n).all() or (fit_n <= 0).any() or (np.floor(fit_n) != fit_n).any():
        raise ValueError("Invalid fitted ZIP-quarter count in model_fit_status.csv.")

    cols = ["model", "contrast", "reference_log", "onshore_wind_ms", *CURVE_FIELDS]
    curves = pd.read_csv(folder / "rate_ratio_curves.csv", usecols=cols)
    primary = curves.loc[curves.model.eq(PRIMARY) & curves.contrast.isin(LAGS)]
    wind = curves.loc[curves.model.eq(WIND) & curves.contrast.eq("lag0")].copy()
    wind["onshore_wind_ms"] = pd.to_numeric(wind.onshore_wind_ms, errors="raise")
    if wind.onshore_wind_ms.nunique() != 2 or not np.isfinite(wind.onshore_wind_ms).all():
        raise ValueError("Expected two finite onshore-wind settings in the saved sensitivity fit.")
    refs = pd.concat([primary.reference_log, wind.reference_log]).to_numpy(dtype=float)
    if not np.isfinite(refs).all() or not np.allclose(refs, refs[0], atol=1e-9, rtol=0):
        raise ValueError("Bloom and wind curves must use the same finite reference exposure.")
    reference = float(refs[0])
    bloom_lines = {lag: validated_curve(primary.loc[primary.contrast.eq(lag)], reference, f"{folder} ({lag})")
                   for lag in LAGS}
    wind_lines = {float(speed): validated_curve(rows, reference, f"{folder} (wind {speed:+.2f} m/s)")
                  for speed, rows in wind.groupby("onshore_wind_ms", sort=True)}
    return ModelRun(folder, settings, bloom_lines, wind_lines, reference, int(fit_n[0]), int(fit_n[1]))


def find_run(root, disease, setting, band, override, model, reader):
    disease_folder = f"{disease}_{setting}_{model}"
    base = root / disease_folder if disease == "Respiratory" else root / "GI_Neurological_Models" / disease_folder
    if override:
        override = Path(override).expanduser()
        candidates = [override if override.is_absolute() else base / override]
    else:
        candidates = sorted(base.glob(f"run_selected_extract_shore{band:02d}km_*"),
                            key=lambda folder: folder.name, reverse=True)

    issues = []
    for folder in candidates:
        try:
            run = reader(folder, disease, setting, band)
        except (OSError, ValueError, KeyError) as error:
            issues.append(f"{folder.name}: {error}")
        else:
            for issue in issues:
                print(f"Skipped {issue}", flush=True)
            return run
    details = "\n".join(issues[:3]) or f"No matching run folders in {base}."
    raise ValueError(f"{disease} {setting}, within {band} km\n{details}")


def select_runs(results_root, setting, overrides, model, reader, diseases=DISEASES):
    keys = [(disease, band) for disease in diseases for band in BANDS]
    unknown = set(overrides) - set(keys)
    if unknown:
        raise ValueError(f"Invalid RUN_OVERRIDES keys: {unknown}. Use (disease, band_km).")
    failures = []
    runs = {}
    for disease, band in keys:
        try:
            runs[disease, band] = find_run(results_root, disease, setting, band,
                                          overrides.get((disease, band)), model, reader)
        except ValueError as error:
            failures.append(str(error))
    if failures:
        raise RuntimeError(f"Could not load all {len(keys)} fitted {setting} {model} runs.\n\n" + "\n\n".join(failures))
    return runs


def load_runs(results_root, setting, overrides, diseases=DISEASES):
    runs = select_runs(results_root, setting, overrides, "DLNM", read_run, diseases)
    reference = next(iter(runs.values())).reference
    if any(not np.isclose(run.reference, reference, atol=1e-9, rtol=0) for run in runs.values()):
        raise ValueError("The selected runs use different reference exposures. Select comparable runs in RUN_OVERRIDES.")

    # These settings define eligibility and adjustment comparability. Older runs
    # may omit the pandemic sensitivity flag, which defaults to false.
    fixed_fields = {
        "denominator_screen": None, "min_bloom_days": None, "count_basis": None,
        "exclude_pandemic_dlnm": False, "dlnm_additional_adjusters": [],
    }
    check_matching_settings(runs, fixed_fields)
    return runs, reference


def check_matching_settings(runs, fixed_fields):
    first = next(iter(runs.values())).settings
    for run in runs.values():
        for key, default in fixed_fields.items():
            if run.settings.get(key, default) != first.get(key, default):
                raise ValueError(f"{key} differs across runs. Check {run.folder} and RUN_OVERRIDES.")


def plot_curve(ax, values, style):
    x, rr, low, high = values.T
    color, linestyle = style
    ax.fill_between(x, low, high, color=color, alpha=.14, linewidth=0)
    ax.plot(x, rr, color=color, linestyle=linestyle, linewidth=1.5)


def limits(curves):
    low = min(1, *(curve[:, 2].min() for curve in curves))
    high = max(1, *(curve[:, 3].max() for curve in curves))
    buffer = max(.005, (high - low) * .055)
    return low - buffer, high + buffer


def make_block(fig, top, bottom, hspace, ratios, x_range, reference, diseases):
    single = len(diseases) == 1
    left = .105 if single else PANEL_LEFT
    grid = fig.add_gridspec(len(diseases), 3, left=left, right=PANEL_RIGHT, top=top, bottom=bottom,
                            wspace=.12, hspace=hspace)
    axes = grid.subplots(sharex=True, sharey=True, squeeze=False)
    if not single:
        for row, disease in enumerate(diseases):
            pos = axes[row, 0].get_position()
            fig.text(.042, (pos.y0 + pos.y1)/2, LABELS[disease], fontsize=8.3,
                     fontweight="bold", va="center", color="#26343e")
    fig.text(.022 if single else .013, (bottom + top)/2, "Adjusted rate ratio", fontsize=8.3,
             rotation=90, va="center", ha="center")

    # Anchor the tick spacing at the RR = 1 line in each block.
    ticks = 1 + MaxNLocator(nbins=4).tick_values(ratios[0] - 1, ratios[1] - 1)
    ticks = ticks[(ticks >= ratios[0]) & (ticks <= ratios[1])]
    for ax in axes.flat:
        ax.set(xlim=x_range, ylim=ratios)
        ax.xaxis.set_major_locator(MultipleLocator(1))
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.tick_params(labelsize=7.3, length=2.6, width=.55, pad=2.4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#788189")
        ax.spines[["left", "bottom"]].set_linewidth(.65)
        ax.grid(axis="y", color="#e1e7e9", linewidth=.65)
        ax.set_axisbelow(True)
        ax.axhline(1, color="#53616a", linestyle=(0, (4, 3)), linewidth=.8)
        ax.axvline(reference, color="#7c8890", linestyle=":", linewidth=.75)
    return axes


def block_legend(fig, letter, y, labels, styles):
    fig.text(.019, y, letter, fontsize=11, fontweight="bold", va="center", color="#182730")
    handles = [Line2D([], [], color=color, linestyle=line, linewidth=1.7) for color, line in styles]
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(.982, y), ncol=len(labels),
               fontsize=8, frameon=False, handlelength=2.4, columnspacing=1.4, borderaxespad=0)


def build_figure(runs, reference, diseases=DISEASES):
    single = len(diseases) == 1
    fig = Figure(figsize=(7.4, 4.7 if single else 9.0), facecolor="white")
    bloom_curves = [curve for run in runs.values() for curve in run.bloom.values()]
    wind_curves = [curve for run in runs.values() for curve in run.wind.values()]
    all_curves = bloom_curves + wind_curves
    x_min = min(curve[0, 0] for curve in all_curves)
    x_max = max(curve[-1, 0] for curve in all_curves)
    pad = max(.025, (x_max - x_min) * .045)
    x_range = x_min - pad, x_max + pad
    x_center = ((.105 if single else PANEL_LEFT) + PANEL_RIGHT) / 2
    band_labels = [f"Within {band} km" for band in BANDS]
    if single:
        band_labels = [f"{label} (n={runs[diseases[0], band].bloom_n:,})"
                       for band, label in zip(BANDS, band_labels)]
    block_legend(fig, "A", .965, band_labels, list(BAND_STYLES.values()))
    bloom = make_block(fig, .874 if single else .906, .577 if single else .552, .22,
                       limits(bloom_curves), x_range, reference, diseases)
    for col, title in enumerate(LAGS.values()):
        bloom[0, col].set_title(title, fontsize=8.1, pad=5, fontweight="bold")
    for row, disease in enumerate(diseases):
        for col, lag in enumerate(LAGS):
            for band in BANDS:
                plot_curve(bloom[row, col], runs[disease, band].bloom[lag], BAND_STYLES[band])
    fig.text(x_center, .516 if single else .507, X_LABEL, fontsize=8.4, ha="center", va="center")

    block_legend(fig, "B", .459 if single else .465, ("Wind 25th percentile", "Wind 75th percentile"), WIND_STYLES)
    wind = make_block(fig, .342 if single else .400, .106 if single else .066, .36,
                      limits(wind_curves), x_range, reference, diseases)
    for col, band in enumerate(BANDS):
        bounds = wind[0, col].get_position()
        fig.text((bounds.x0 + bounds.x1)/2, .402 if single else .430, f"Within {band} km",
                 fontsize=8.5, fontweight="bold", ha="center", va="center")
    for row, disease in enumerate(diseases):
        for col, band in enumerate(BANDS):
            ax = wind[row, col]
            for (speed, line), style, (x, align) in zip(
                runs[disease, band].wind.items(), WIND_STYLES, ((.12, "left"), (.88, "right"))
            ):
                plot_curve(ax, line, style)
                ax.text(x, 1.03, f"{speed:+.2f} m/s".replace("-", "−"),
                        transform=ax.transAxes, ha=align, va="bottom", color=style[0], fontsize=7.2)
    fig.text(x_center, .034 if single else .022, X_LABEL, fontsize=8.4, ha="center", va="center")
    return fig


