"""Open in Spyder and press F5 to combine three completed inpatient DLNM runs.

The 5, 10, and 20 km run folders below are the inputs. The script plots their
saved rate-ratio curves and writes a PDF and PNGs to Combined_Figures.
"""

import json
import os
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

DATA = Path(os.environ.get(
    "RED_TIDE_DATA_ROOT",
    (Path.home() / "Red Tide" / "Data"),
))
RESULTS = DATA / "ML Models" / "Respiratory_IN_DLNM"
RUNS = {
    5: "run_selected_extract_shore05km_20261204_162922_741925",
    10: "run_selected_extract_shore10km_20261204_162822_716845",
    20: "run_selected_extract_shore20km_20261204_162954_082469",
}
OUTPUT = RESULTS / "Combined_Figures"

PRIMARY = "negative_binomial_dlnm"
WIND = "wind_modifier_lag0"
BAND_STYLES = {5: ("#ab4b26", "--"), 10: ("#14757b", "-"), 20: ("#584785", "-.")}
CONTRASTS = {"lag0": "Current quarter", "lag1": "Previous quarter", "joint": "Current + previous quarters"}
EXPOSURE_LABEL = r"Quarterly mean of $\log(1 + \mathit{K.\ brevis}\ \mathrm{cells/L})$"


def load_run(band, folder):
    for name in ("run_settings.json", "model_fit_status.csv", "rate_ratio_curves.csv"):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"Missing {folder / name}. Check DATA and RUNS at the top of this script.")
    settings = json.loads((folder / "run_settings.json").read_text(encoding="utf-8-sig"))
    expected = {
        "model": "DLNM", "setting": "IN", "profile": "selected_extract",
        "shoreline_band_km": band, "outcome_years": [2013, 2023],
    }
    if any(settings.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Expected the {band} km selected-extract inpatient DLNM for 2013-2023 in {folder}.")
    status = pd.read_csv(folder / "model_fit_status.csv").set_index("model")
    if status["status"].get(PRIMARY) != "ok":
        raise ValueError(f"The primary DLNM did not complete in {folder}. Check model_fit_status.csv.")
    curves = pd.read_csv(folder / "rate_ratio_curves.csv")
    models = [PRIMARY, WIND] if status["status"].get(WIND) == "ok" else [PRIMARY]
    curves = curves.loc[curves.model.isin(models)]
    print(f"{band} km: {folder}", flush=True)
    return curves, int(status.loc[PRIMARY, "n"])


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
        ax.axvline(reference, color="#849199", linewidth=0.85, linestyle=":", label="_nolegend_")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y", color="#dfe8eb")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Adjusted rate ratio")
    return fig, axes


def make_bloom_figure(runs, reference):
    fig, axes = new_figure("Bloom exposure and respiratory inpatient discharges",
                          "Florida Gulf Coast, 2013-2023 | Negative-binomial DLNM | Selected records",
                          reference)
    for ax, (contrast, title) in zip(axes, CONTRASTS.items()):
        for band, (curves, n_rows) in runs.items():
            block = curves.loc[curves.model.eq(PRIMARY) & curves.contrast.eq(contrast)]
            color, style = BAND_STYLES[band]
            plot_curve(ax, block, color, style, f"Within {band} km ({n_rows:,} ZIP-quarters)")
        ax.set_title(title, loc="left", fontsize=11.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=3, loc="lower left", bbox_to_anchor=(0.055, 0.785),
               frameon=False, borderaxespad=0)
    return fig


def make_wind_figure(runs, reference):
    fig, axes = new_figure("Wind sensitivity of the current-quarter bloom association",
                          "Respiratory inpatient discharges | Each panel uses its band's wind quartiles", reference)
    for ax, (band, (curves, _)) in zip(axes, runs.items()):
        block = curves.loc[curves.model.eq(WIND) & curves.contrast.eq("lag0")]
        wind_groups = list(block.groupby("onshore_wind_ms"))
        if len(wind_groups) != 2:
            raise ValueError(f"Expected two saved wind curves for the {band} km run.")
        for (speed, rows), (color, style) in zip(wind_groups, (("#14757b", "-"), ("#ab4b26", "--"))):
            plot_curve(ax, rows, color, style, f"{speed:+.2f} m/s")
        ax.set_title(f"Within {band} km", loc="left", fontsize=11.5)
        ax.legend(title="Onshore wind component", loc="upper left", frameon=False)
    return fig


def main():
    runs = {band: load_run(band, RESULTS / folder) for band, folder in RUNS.items()}
    references = pd.concat([curves.loc[curves.model.eq(PRIMARY), "reference_log"]
                            for curves, _ in runs.values()]).unique()
    if len(references) != 1 or not np.isfinite(references[0]):
        raise ValueError("The three runs must use one common bloom reference to compare rate ratios.")
    with mpl.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans"}):
        reference = references[0]
        figures = [(make_bloom_figure(runs, reference), "IN_DLNM_Bloom_Rate_Ratios_5km_10km_20km.png")]
        missing_wind = []
        for band, (curves, _) in runs.items():
            wind = curves.loc[curves.model.eq(WIND) & curves.contrast.eq("lag0")]
            if wind.onshore_wind_ms.nunique() != 2 or not wind.reference_log.eq(reference).all():
                missing_wind.append(f"{band} km")
        if missing_wind:
            print(f"Wind figure skipped. Comparable fitted wind curves are missing for {', '.join(missing_wind)}.",
                  flush=True)
        else:
            figures.append((make_wind_figure(runs, reference), "IN_DLNM_Onshore_Wind_Sensitivity_5km_10km_20km.png"))
        OUTPUT.mkdir(parents=True, exist_ok=True)
        pdf_path = OUTPUT / "Respiratory_IN_DLNM_5km_10km_20km_Comparison.pdf"
        with PdfPages(pdf_path) as pdf:
            for fig, _ in figures:
                pdf.savefig(fig)
        print(pdf_path, flush=True)
        for fig, name in figures:
            path = OUTPUT / name
            fig.savefig(path, dpi=350)
            print(path, flush=True)


if __name__ == "__main__":
    main()
