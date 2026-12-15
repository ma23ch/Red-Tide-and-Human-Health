# Reviewer guide

*Red Tide Exposure and Quarterly Healthcare Use for Respiratory, Gastrointestinal, and Neurological Conditions Along Florida’s Gulf Coast, 2013–2023*

## Download and set up

Download the [submission code archive](https://github.com/ma23ch/Red-Tide-and-Human-Health/blob/4c8ac80da6b43b798c2102400470520418f26eaf/Red%20Tide%20Project%20Code.zip) and extract it. Open a terminal in the extracted `Red-Tide-and-Human-Health` folder, which contains `manuscript/`. The reference run used Python 3.12.16.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r manuscript/requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s manuscript -v
.\.venv\Scripts\python.exe manuscript/run.py demo
.\.venv\Scripts\python.exe manuscript/run.py summary
```

**Linux and macOS**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r manuscript/requirements.txt
.venv/bin/python -m unittest discover -s manuscript -v
.venv/bin/python manuscript/run.py demo
.venv/bin/python manuscript/run.py summary
```

**Spyder.** Select a Python environment that has the listed dependencies and a compatible Spyder kernel. Open `manuscript/run.py` and run the whole file with F5. The script defaults to the synthetic example. Set `MODE = "summary"` to generate the graphical abstract. The editable Word-table exporter uses the Python standard library.

## Checks available to all reviewers

| Check | What to inspect |
| --- | --- |
| Automated tests | Nine tests exercise model fitting, lag contrasts, training and test separation, output checks, and Word export. |
| `demo` | Simulated counts for 32 areas in eight synthetic counties. The output includes a joint-exposure plot, rate-ratio estimates, temporal validation, and held-out prediction metrics. These results illustrate the workflow using simulated data. |
| `summary` | The graphical abstract reconstructed from rounded manuscript estimates for respiratory emergency department (ED) records within 10 km of the shoreline. |

Both examples save their files in a new folder under `manuscript/examples/`. A completed run includes `complete.json` with output checksums.

## Reported results to compare

| Manuscript location | Respiratory ED results within 10 km |
| --- | --- |
| Table 2 and Figure 5 | At the 75th-percentile joint contrast, RR 1.038 (95% CI 0.964–1.119) for the DLNM and 1.048 (0.980–1.120) for the GAM. |
| Table S4 and graphical abstract | At the exploratory 90th-percentile joint contrast, the GAM RR was 1.082 (1.023–1.144) and reached 1.004 (0.971–1.038) with year–quarter intercepts and fixed smoothing penalties. |
| Table 3 and Figure 7 | Mean Poisson deviance was 13.319 for historical seasonal rates, 16.224 for the expanded ZIP GAM, and 34.532 for expanded XGBoost. |
| Table S5 and Figure 8 | Adding bloom predictors increased deviance by 4.24% for the archived XGBoost model pair and by 0.63% when retrained with the original seed. The ten paired refits ranged from −0.84% to +4.48% (median +0.80%). |

A joint contrast sets the current and preceding quarter to the same bloom index and uses zero in both quarters as the reference. The 75th percentile is the primary contrast. The 90th percentile is exploratory. The archive’s `manuscript/OUTPUTS.md` links each manuscript item to the corresponding code and inputs.

## Full study reproduction

The authorized workflow covers 18 combinations of diagnosis group, care setting, and shoreline band. A rerun in the reference environment reproduced all 14 model-output CSVs at the level of parsed values. The rendering workflow generated 16 graphics and 15 editable table blocks. The GIS map in Figure 1 is a separate asset.

With authorized access to the study archive, use `check` to verify the reference files and tables, `render` to generate figures and tables from the archived summaries, and `refit` to reconstruct the samples and compare new results with the reference. Exact paths, dependencies, and tolerances are documented in `manuscript/METHODS.md` within the extracted archive. Access to hospital records and release of derived data require authorization from the data custodian.

The archived XGBoost models reproduced their saved prediction scores. An alternate software environment yielded a different series of seed refits. The cause remains unresolved, and Table S5 reports the archived models and paired retraining results separately.
