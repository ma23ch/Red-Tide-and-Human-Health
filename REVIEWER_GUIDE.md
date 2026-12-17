[Download the reviewer-resolution code archive](Red_Tide_Public_Code_Reviewer_Resolution.zip). Extract the ZIP before using the paths and commands below. All linked technical files are contained in the extracted archive.

# Reviewer guide — original manuscript and exploratory predictive extension

*Red Tide Exposure and Quarterly Healthcare Use for Respiratory, Gastrointestinal, and Neurological Conditions Along Florida’s Gulf Coast, 2013–2023*

The reviewed reference is the original submission archive published at commit `4c8ac80da6b43b798c2102400470520418f26eaf`. The original GitHub guide is preserved at commit `ca233fb723601d9aaac94a6e7226c2e554f1eafd`. The revision adds verification and a separate research extension; it does not replace the frozen reference or its figures/tables.

## 1. Start here (public, no hospital data)

Run at the root of the extracted package containing `manuscript/`. Python 3.12.16 was used. Keep environments separate.

Windows PowerShell:
```powershell
py -3.12 -m venv .venv-review
.\.venv-review\Scripts\python.exe -m pip install -r manuscript/requirements_verified.txt
.\.venv-review\Scripts\python.exe manuscript/review.py public
```
Linux/macOS:
```bash
python3.12 -m venv .venv-review
.venv-review/bin/python -m pip install -r manuscript/requirements_verified.txt
.venv-review/bin/python manuscript/review.py public
```
Spyder: choose the compatible Python environment and open `manuscript/review.py`. Run the entire file using F5. Default `MODE="public"`. The workflow runs the original nine tests, ten new hybrid-feature tests, original synthetic example, rounded-reference graphical abstract and a separate synthetic seasonal-offset model with four tuning candidates. It writes checksummed outputs and logs under `manuscript/examples/`. No protected records are required.

## 2. Authorized independent verification

Use data-custodian-approved local storage and the matching authorized ML Models archive. The original reference and revised pipeline never require publishing patient data.

```bash
python manuscript/review.py authorized --source "/approved/study/ML Models(5).zip" --out "/approved/study/runs"
python manuscript/review.py render --source "/approved/study/ML Models(5).zip" --out "/approved/study/runs"
python manuscript/review.py refit --source "/approved/study/ML Models(5).zip" --out "/approved/study/runs" --jobs 4
```

`authorized` checks every frozen reference/input digest and all 15 table block hashes, independently recomputes seasonal rates and scalar prediction metrics for all 18 samples using reconstructed panels and saved booster predictions, and conducts two identical CPU/single-thread refits at each of ten paired seeds for respiratory ED at 10 km. It records software/build information, matrix/encoding checksums, run settings, repeated-prediction identity, and comparison against the reference. The seed audit receipt and any study-derived results belong in controlled storage.

`render` reproduces 16 graphics and 15 table blocks from archived summaries; Figure 1 remains a separate GIS asset. `refit` reconstructs 18 study samples and checks all 14 output CSVs against the reference. It stops if any field exceeds tolerance; discrepancies are not silently overwritten. `complete.json` signifies successful completion of the requested mode, not validation of another environment or clinical efficacy. Original `manuscript/run.py` remains available; see `manuscript/METHODS.md` and `manuscript/OUTPUTS.md`.

### Results of the executed reviewer checks (December 16, 2026)

| Verification | Observed outcome |
| --- | --- |
| Public tests | 19/19 passed, with original and hybrid synthetic exercises completed |
| Original reference table blocks | 15/15 matched |
| Original rendering | 16 graphics rendered |
| Independent scalar prediction metrics | 1,080/1,080 within absolute tolerance 1e-6 |
| Full refit (18 diagnosis/setting/shoreline cohorts) | 13/14 output CSVs exactly matched as parsed values; seed-sensitivity CSV differed |
| Identical-environment seed repeats | 20/20 model–seed pairs reproduced predictions and model bytes exactly |

These checks use authorized prepared healthcare inputs. They establish analytic reconstruction and numerical verification, not independent re-extraction of the restricted source records, prospective predictive validation, or healthcare reporting-time availability. Keep underlying data and the private audit evidence in approved storage. The cross-environment seed discrepancy remains explicitly open.

## 3. Reference comparisons (original manuscript)

| Manuscript location | Respiratory ED within 10 km, original reference |
| --- | --- |
| Table 2 and Figure 5 | Joint 75th percentile: DLNM RR 1.038 (0.964–1.119); GAM 1.048 (0.980–1.120). |
| Table S4 and graphical abstract | Exploratory joint 90th percentile: GAM RR 1.082 (1.023–1.144); with year-quarter intercepts and fixed smoothing penalties, 1.004 (0.971–1.038). |
| Table 3 and Figure 7 | Mean Poisson deviance: seasonal 13.319; expanded ZIP GAM 16.224; expanded original XGBoost 34.532. |
| Table S5 and Figure 8 | Original saved pair: adding bloom changes deviance by +4.24%; original-seed refit +0.63%; 10 paired seed refits range −0.84 to +4.48%, median +0.80%. |

Joint contrast sets both lag 0 and lag 1 to the specified intensity vs both zero. The 75th percentile is primary; the 90th percentile is exploratory. These values are from the previously reviewed manuscript, not new hybrid estimates.

## 4. Reproducibility caveat and investigation

`requirements.txt` pins the historic reference XGBoost 3.4.1 environment. `requirements_verified.txt` pins the independently exercised XGBoost 3.1.3 CPU environment. They are intentionally different. Use the historic environment when comparing against the historic random-seed results, and keep full receipts for both; never blend historical saved-booster results with new seed refits or relabel one as the other. The current full-refit workflow reruns all model families, whereas the targeted seed audit isolates the original 10-km ED paired settings, inputs and predictions. Repeatability on one environment does not guarantee identity between versions, compiler builds or hardware. A version-only controlled rerun with identical matrices and dependency versions is still needed to establish the cause of the historical seed mismatch.

## 5. Separate exploratory hybrid extension

The original XGBoost underperformed historical seasonal rates. The separate respiratory-only extension uses a log seasonal expected-count base margin, categorical ZIP, geographic/historical rates, strict calendar lags and optional previous health counts, with 50 seeded parameter candidates, four shrinkage weights, and an explicit zero-correction fallback selected in expanding 2017–2021 validation folds. It scores the original 2022–2023 cohorts. Models with and without concentration features use matched information. Original saved models, association models and table hashes are unchanged.

```bash
python manuscript/review.py hybrid --source "/approved/study/ML Models(5).zip" --out "/approved/study/runs" --settings ED IN --bands 5 10 20 --trials 50 --jobs 4
python manuscript/review.py adaptive --source "/approved/study/ML Models(5).zip" --out "/approved/study/runs" --settings ED IN --bands 10 --trials 50 --jobs 4
```

Use `requirements_verified.txt` to match the exercised new analysis. See `manuscript/hybrid/README.md`. The extension is not an independent prospective validation. The 2022–2023 scores had been inspected before the redesign. Rolling-prior-health experiments assume prior records are available; administrative release times have not been established. Stronger benchmarks (prior-year persistence and blended seasonal/prior-year rate) are shown. Report development-selected zero-weight fallback separately from the best strictly positive correction. Do not infer a causal red tide effect from prediction skill. Do not claim the gastrointestinal or neurological models were improved by the respiratory-only extension.

## 6. Data and documentation

The current public package contains code, simulated inputs and previously published rounded summary values only. The reviewed archive, fitted health-derived models, ZIP-quarter counts, individual records, private predictions and unpublished aggregate study results must remain in approved storage unless the data custodian specifically approves release. Verify the `AI_USE.md` and final manuscript before submission. 
