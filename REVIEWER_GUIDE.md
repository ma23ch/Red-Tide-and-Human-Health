[Download the comprehensive public reproducibility ZIP](https://github.com/ma23ch/Red-Tide-and-Human-Health/blob/main/Red_Tide_Public_Reproducibility_Package.zip). Extract the ZIP using 7-Zip or Python 3.12 (e.g. `python -m zipfile -e Red_Tide_Public_Reproducibility_Package.zip .`) before using the paths and commands below. Large CSVs use lossless ZIP-LZMA compression. Version 1.1.0 (December 17, 2026). The sole current public ZIP includes both the original reference workflow and separate exploratory extension. Prior source commits remain traceable. This public ZIP contains prepared environmental and geographic data, code and synthetic verification outputs, never restricted health inputs.

# Reviewer guide — original manuscript and exploratory predictive extension

*Red Tide Exposure and Quarterly Healthcare Use for Respiratory, Gastrointestinal, and Neurological Conditions Along Florida’s Gulf Coast, 2013–2023*

The reviewed reference is the original submission archive published at commit `4c8ac80da6b43b798c2102400470520418f26eaf`. The original GitHub guide is preserved at commit `ca233fb723601d9aaac94a6e7226c2e554f1eafd`. The revision adds verification and a separate research extension; it does not replace the frozen reference or its figures/tables.

## 1. Start here (public, no hospital data)

Run at the root of the extracted comprehensive public package, with `Code/manuscript/`. Start with `python Verify_Public_Package.py` to check file integrity and public data schema manifests. Python 3.12.16 was used. Keep environments separate.

Windows PowerShell:
```powershell
py -3.12 -m venv .venv-review
.\.venv-review\Scripts\python.exe -m pip install -r Code/manuscript/requirements_verified.txt
.\.venv-review\Scripts\python.exe Code/manuscript/review.py public
```
Linux/macOS:
```bash
python3.12 -m venv .venv-review
.venv-review/bin/python -m pip install -r Code/manuscript/requirements_verified.txt
.venv-review/bin/python Code/manuscript/review.py public
```
Spyder: choose the compatible Python environment and open `Run_Public_Review_Spyder.py`. Alternatively, open `Code/manuscript/review.py`. Run the entire file using F5. Default `MODE="public"`. The workflow runs the original nine tests, ten new hybrid-feature tests, original synthetic example, rounded-reference graphical abstract and a separate synthetic seasonal-offset model with four tuning candidates. The public launcher writes new checksummed outputs and logs under `public_runs/`; run `python Code/manuscript/independent_validation/Test_Independent_Validation.py` separately for seven synthetic validation-contract tests; the code entry point defaults to `Code/manuscript/examples/`. No protected records are required.

## 2. Authorized independent verification

Use data-custodian-approved local storage and the matching authorized ML Models archive. The original reference and revised pipeline never require publishing patient data.

```bash
python Code/manuscript/review.py authorized --source "/approved/study/ML Models(5).zip" --out "/approved/study/runs"
python Code/manuscript/review.py render --source "/approved/study/ML Models(5).zip" --out "/approved/study/runs"
python Code/manuscript/review.py refit --source "/approved/study/ML Models(5).zip" --out "/approved/study/runs" --jobs 4
```

`authorized` checks every frozen reference/input digest and all 15 table block hashes, independently recomputes seasonal rates and scalar prediction metrics for all 18 samples using reconstructed panels and saved booster predictions, and conducts two identical CPU/single-thread refits at each of ten paired seeds for respiratory ED at 10 km. It records software/build information, matrix/encoding checksums, run settings, repeated-prediction identity, and comparison against the reference. The seed audit receipt and any study-derived results belong in controlled storage.

`render` reproduces 16 graphics and 15 table blocks from archived summaries; Figure 1 remains a separate GIS asset. `refit` reconstructs 18 study samples and checks all 14 output CSVs against the reference. It stops if any field exceeds tolerance; discrepancies are not silently overwritten. `complete.json` signifies successful completion of the requested mode, not validation of another environment or clinical efficacy. Original `Code/manuscript/run.py` remains available; see `Code/manuscript/METHODS.md` and `Code/manuscript/OUTPUTS.md`.

### Results of the executed reviewer checks (December 17, 2026)

The original historical reference environment is now verified afresh: Python 3.12.16, XGBoost CPU 3.4.1, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0. Source fingerprint matched the original prepared archive.

| Verification | Fresh observed outcome |
| --- | --- |
| Public original and exploratory extension tests | 19/19 passed; original and hybrid synthetic exercises completed |
| Additional independent validation contract tests | 7/7 passed (simulated data only) |
| Original reference and candidate table blocks | 15/15 matched in each |
| Original rendering | 16 PDF and 16 PNG graphics rendered; separate GIS Figure 1 not reproduced |
| Independent scalar prediction metrics | 1,080/1,080 within absolute tolerance 1e-6 |
| Full refit (18 diagnosis/setting/shoreline cohorts) | **14/14 parsed CSVs exactly matched; maximum parsed numeric difference 0** |
| Historical seed comparisons | 20/20 archived deviance values exact, paired percentage-point differences zero |
| Repeated models at identical seeds | 20/20 prediction vectors and serialized models exact |
| Full-refit receipt | All 66 recorded file hashes checked |
| Recreated parameter candidate list | 50/50 matched seeded generator |

The prior December 16 audit using XGBoost 3.1.3 matched 13/14 CSVs: the historical seed-sensitivity file differed, despite 20/20 identical within-environment repeats. The fresh 3.4.1 audit resolves historical reference reproducibility while preserving the cross-version distinction. The study's prepared archive, independent calculation workbook, full refit outputs, matrix and seed receipts, and healthcare reconciliation evidence remain in controlled storage; see Research Ethics and Data Availability. Prepared-source verification is not independent primary AHCA encounter-record extraction, prospective prediction validation, or proof of reporting-time availability.

To reproduce original numerical results in a separate reference environment, install `Code/manuscript/requirements.txt` rather than `requirements_verified.txt` and run the authorized and strict refit commands above. The 3.1.3 file remains appropriate for the exploratory hybrid only. See `Verification/20261217_Reference_Environment/Reference_Audit_Summary.json`.

## 3. Reference comparisons (original manuscript)

| Manuscript location | Respiratory ED within 10 km, original reference |
| --- | --- |
| Table 2 and Figure 5 | Joint 75th percentile: DLNM RR 1.038 (0.964–1.119); GAM 1.048 (0.980–1.120). |
| Table S4 and graphical abstract | Exploratory joint 90th percentile: GAM RR 1.082 (1.023–1.144); with year-quarter intercepts and fixed smoothing penalties, 1.004 (0.971–1.038). |
| Table 3 and Figure 7 | Mean Poisson deviance: seasonal 13.319; expanded ZIP GAM 16.224; expanded original XGBoost 34.532. |
| Table S5 and Figure 8 | Original saved pair: adding bloom changes deviance by +4.24%; original-seed refit +0.63%; 10 paired seed refits range −0.84 to +4.48%, median +0.80%. |

Joint contrast sets both lag 0 and lag 1 to the specified intensity vs both zero. The 75th percentile is primary; the 90th percentile is exploratory. These values are from the previously reviewed manuscript, not new hybrid estimates.

## 4. Historical seed discrepancy — reference reproduction resolved

The new controlled audit reproduces the original 3.4.1 seed series exactly in the tested reference environment (20/20 archived deviance values, zero paired percentage-point difference). Training and test matrix fingerprints, encoding, parameters, Python, NumPy, pandas, SciPy and reported build flags matched the earlier 3.1.3 audit. Its alternate seed series is a version/build-sensitive result, not evidence of random nondeterminism within either environment. The exact internal algorithm/compiled-code cause was not isolated. Do not replace historic Table S5 values with results from 3.1.3. Preserve both full receipts and environment pins.

## 5. Separate exploratory hybrid extension

The original XGBoost underperformed historical seasonal rates. The separate respiratory-only extension uses a log seasonal expected-count base margin, categorical ZIP, geographic/historical rates, strict calendar lags and optional previous health counts, with 50 seeded parameter candidates, four shrinkage weights, and an explicit zero-correction fallback selected in expanding 2017–2021 validation folds. It scores the original 2022–2023 cohorts. Models with and without concentration features use matched information. Original saved models, association models and table hashes are unchanged.

```bash
python Code/manuscript/review.py hybrid --source "/approved/study/ML Models(5).zip" --out "/approved/study/runs" --settings ED IN --bands 5 10 20 --trials 50 --jobs 4
python Code/manuscript/review.py adaptive --source "/approved/study/ML Models(5).zip" --out "/approved/study/runs" --settings ED IN --bands 10 --trials 50 --jobs 4
```

Use `requirements_verified.txt` to match the exercised new analysis. See `Code/manuscript/hybrid/README.md`. The extension is not an independent prospective validation. The 2022–2023 scores had been inspected before the redesign. Rolling-prior-health experiments assume prior records are available; administrative release times have not been established. Stronger benchmarks (prior-year persistence and blended seasonal/prior-year rate) are shown. Report development-selected zero-weight fallback separately from the best strictly positive correction. Do not infer a causal red tide effect from prediction skill. Do not claim the gastrointestinal or neurological models were improved by the respiratory-only extension. Prior private results favor the fixed-history hybrid relative to fixed seasonal climatology but not universally versus stronger health-history benchmarks. Changes in features, model structure and tuning were not isolated by an ablation; the 50-trial real-data experiment was not repeated during this new reference audit.

## 6. Independent temporal validation and forecast interpretation

The 2022–2023 holdout was examined before redesign and must not be relabelled independent validation. No new authorized, untouched outcome dataset or forecast-vintage covariate archive has been supplied. The design in [INDEPENDENT_VALIDATION_PROTOCOL.md](INDEPENDENT_VALIDATION_PROTOCOL.md) is ready for investigator/custodian registration before unlocking new outcomes.

The supplied runner fits the fixed-history respiratory ED 10-km candidate on data through 2021 only, uses the predefined 2017–2021 folds and zero-fallback rule, freezes outcome-free predictions for post-2023 quarters, and scores separately on exactly matched reconciled keys after custodian unlock. Seven synthetic tests passed; these establish the guardrail and scoring mechanics only, not empirical transfer performance. The primary baseline is fixed seasonal climatology; fixed last-training-year persistence and its prespecified blend are additional benchmarks. Dynamic health-history models require separately registered reporting-vintage and information-set comparisons. Prospective mode requires issuance before the target quarter and archived issue-time forecast covariates. Concurrent observed environmental inputs constitute retrospective prediction, even with independent health outcomes.

## 7. Research ethics, controlled reviewer access, and author disclosure

[RESEARCH_ETHICS_AND_DATA_AVAILABILITY.md](RESEARCH_ETHICS_AND_DATA_AVAILABILITY.md) documents the public/restricted boundary, an institutional authorization pathway, and the outstanding confirmation of applicable IRB/determination and agreement scope. The reviewer evidence set contains the independent spreadsheet, health analytical verification and detailed receipts, held separately for authorized users only. Contact the research team via the maintainer to arrange custodian-approved access; do not request or post private data on public GitHub. No access is granted by this guide. A public reviewer can reproduce the synthetic workflow and inspect audit counts. The protected prepared health archive and derived study outputs are not distributed.

Public-source inventories and attribution are in `Data/PUBLIC_DATA_INVENTORY.csv` and `Data/DATA_SOURCES.md`. The repository includes a concise author disclosure in `Code/AI_USE.md`, citation metadata (`CITATION.cff`), version history (`CHANGELOG.md`) and MIT code license (`LICENSE`) with scope limits (`LICENSING.md`). Verify applicable ethics and data-access terms and any journal-specific disclosure before submission.

## 8. Release verification

Public assembly includes the 28 allowlisted public environmental and geography inputs, public-safe summary of verification counts, code and synthetic results. For integrity verification, run `Verify_Public_Package.py` after extraction. Real-data outputs belong only in approved storage outside the public project. Do not treat the manifest, synthetic examples or successful refit as independent epidemiological or clinical validation.
