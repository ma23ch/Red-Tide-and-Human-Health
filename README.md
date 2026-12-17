# Red tide and quarterly healthcare use along Florida’s Gulf Coast

Companion reproducibility materials for *Red Tide Exposure and Quarterly Healthcare Use for Respiratory, Gastrointestinal, and Neurological Conditions Along Florida’s Gulf Coast, 2013–2023*.

**Version 1.1.0 — December 17, 2026.**

## Download and run

- [Comprehensive public reproducibility ZIP](https://github.com/ma23ch/Red-Tide-and-Human-Health/blob/main/Red_Tide_Public_Reproducibility_Package.zip) — revised model code, prepared public-source environmental and population/geography inputs, model design, simulated verification examples, README, reviewer guide, data provenance and integrity manifest.
- [Reviewer guide](REVIEWER_GUIDE.md) — public checks, access-controlled verification and exploratory predictive extension.
- [Independent validation protocol](INDEPENDENT_VALIDATION_PROTOCOL.md) — prespecified design proposal and outcome-blind runner (real-data evaluation pending).
- [Research ethics and data availability](RESEARCH_ETHICS_AND_DATA_AVAILABILITY.md) — authorized-access pathway and ethics status.
- [Citation](CITATION.cff) · [Changelog](CHANGELOG.md) · [MIT code license](LICENSE) · [licensing scope](LICENSING.md).

The comprehensive ZIP is the sole current public reproducibility archive; prior commits remain in Git history for scientific traceability.

Archive: 148 entries, 16,300,036 bytes; SHA-256: `f57b54dfb158f589f291043528835fc1a852b412762d90708d359d20ebe9fb1b`. The archive itself passes 147 manifest hashes and 28 public data inventory checks.

Extract the comprehensive public ZIP with 7-Zip or Python 3.12 (large CSVs use lossless ZIP-LZMA compression, which some native ZIP viewers do not support). From the directory containing the downloaded file: 

```bash
python -m zipfile -e Red_Tide_Public_Reproducibility_Package.zip .
```

Enter the extracted folder. Run the archive integrity check first:

```bash
python Verify_Public_Package.py
```

In Spyder, choose a compatible Python 3.12 environment, open `Run_Public_Review_Spyder.py` and run the entire file (F5). The default mode uses only simulated healthcare data. To run real model fitting, access-controlled source data must be obtained separately through the approved data custodian workflow. See the reviewer guide; do not place controlled data or derived model outputs in this repository.

## Package organization

| Folder/file | Contents |
|---|---|
| `Code/` | Revised DLNM, GAM, XGBoost, seasonal-offset/ZIP-feature/lagged XGBoost and adaptive hybrid code, tests, model plotting code, requirements, original technical documentation, AI-use statement. |
| `Data/Prepared_Environmental/` | 2013–2023 ZIP-day K. brevis observations/derived exposures (5, 10, 20 km bands), ZIP-day wind, ZIP-quarter ozone and PM2.5, county-quarter PRISM temperature/precipitation, coverage and shoreline tables. |
| `Data/Environmental_Source_Audits/` | Public-source environmental sampling and geometry audits, derived ERA5 grid-day wind, grid lookup and quality metadata, FWC bloom measurements with shoreline distances. |
| `Data/Population_and_Geography/` | ACS-based population denominators and ZCTA geographic screens, NOAA-based shoreline vector and ZIP-area geometry. No healthcare record counts. |
| `Data/PUBLIC_DATA_INVENTORY.csv` | Public data table provenance, fields, record/feature counts and SHA-256; 28 environmental and geographic datasets/audits reviewed against explicit schemas. |
| `Data/DATA_SOURCES.md` | Source links, attribution and preparation notes, including column omissions for local paths and workbook crosswalk metadata. |
| `Model_Design/` | 50 predefined hyperparameter candidates regenerated from the seeded search code without accessing any health response; features and information-set definitions. Not fitted parameter selections. |
| `Verification/` | Previously executed synthetic test logs and numerical synthetic validation outputs; summary-level authorized audit status already disclosed in the prior public guide. |
| `SHA256_MANIFEST.csv` / `Verify_Public_Package.py` | File integrity checks. |

The public-source environmental and population datasets are prepared study-region tables, not a new download of the complete raw agency archives. The geographic field `residence_zip` is a ZIP-area matching key; it does not identify an individual's residence. The denominator tables do not establish whether a healthcare encounter was observed. Blank values indicate missingness and must not be silently recoded as observed zeros. Code that uses the full historical study archive requires separately authorized original inputs.

## Verification status — reference environment resolved

Fresh computational audit on **December 17, 2026**, using Python 3.12.16 and **XGBoost CPU 3.4.1**, the historical reference environment. The source fingerprint matched the original prepared, authorized archive.

| Check | Result |
|---|---:|
| Original model-output files, 18 diagnosis/setting/band cohorts | **14/14 parsed CSVs exactly matched; maximum parsed numeric difference 0** |
| Original manuscript table blocks | 15/15 matched |
| Figures | 16 individual PDF and 16 PNG graphics rendered (GIS Figure 1 separate) |
| Independent scalar prediction metric calculations | 1,080/1,080 within absolute tolerance 1e-6 |
| Historical seed audit | 20/20 archived model–seed deviance results exact; paired seed changes exact |
| Same-environment repeated predictions/model bytes | 20/20 model–seed pairs exact |
| Full-refit completion receipt | 66/66 recorded hashes independently checked |
| Original and exploratory extension public tests | 19/19 passed |
| Additional independent-validation synthetic tests | 7/7 passed |
| Seeded candidate design | 50/50 configurations matched |

The earlier December 16 audit with XGBoost CPU 3.1.3 reproduced 13/14 parsed CSVs (only seed sensitivity differed), with 20/20 identical within-environment repeats. The new audit resolves reference-environment reproducibility: the original 3.4.1 environment reproduces its archived seed series exactly, whereas 3.1.3 differs despite matching matrix, encoding and parameter fingerprints. This supports version/build dependence but does not identify the particular internal cause. Preserve both results and dependency files; use requirements.txt for original estimates and requirements_verified.txt for the separate hybrid extension.

A prior authorized reconstruction checked 42 private panels (18 association, 18 prediction, 6 respiratory hybrid). Public data schemas (28 entries) and the package manifest are checked locally; private calculation details remain access-controlled. These checks used prepared analytical inputs; primary record extraction/deduplication was not independently verified. The 50-trial real-data tuning experiment was not rerun on December 17. See `Verification/20261217_Reference_Environment/Reference_Audit_Summary.json` for the public-safe audit summary.

## Code, data access, and interpretation

Public contents were constructed by allowlist. The complete original prepared study archive, health-derived ZIP-quarter counts, individual healthcare records, integrated health-response panels and prior-utilization features, fitted health models, row predictions, detailed health-derived numerical audits and unpublished study results are not distributed publicly. A separate private reproducibility bundle is available to authorized investigators through the approved data custodian workflow; no public access to those records is implied. Public copies of environmental data are attributed in `Data/DATA_SOURCES.md`.

The original XGBoost underperformed historical seasonal climatology. The new respiratory-only extension tests log seasonal expected-count offsets, ZIP-level features, strictly calendar-based lags, expanding validation, 50 parameter candidates and shrinkage including a zero-correction fallback. The 2022–2023 scores had already been inspected; these analyses are retrospective and exploratory, not an independent prospective forecast, and healthcare reporting-time availability is not established. These results do not demonstrate universal superiority to health-history persistence/blend baselines or isolate tuning from feature changes. The new independent temporal validation runner freezes the 2013–2021 development design before unlocking previously unexamined post-2023 outcomes. **No new independent health outcomes or verified issue-time forecast predictors have been supplied; real-data independent evaluation has not been performed.** A prospective forecast must use only predictors available before the target quarter, including forecast—not realized—environmental values. Retrospective concurrent-quarter prediction is not an operational forecast.

See [Research Ethics and Data Availability](RESEARCH_ETHICS_AND_DATA_AVAILABILITY.md) for access and institutional confirmation requirements. The author disclosure is contained there and in `Code/AI_USE.md`. Use the original workflow in the comprehensive package to reproduce manuscript estimates with authorized inputs. Cite the software version and commit using CITATION.cff, and cite data providers and the manuscript separately.
