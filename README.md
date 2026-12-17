# Red tide and quarterly healthcare use along Florida’s Gulf Coast

Companion reproducibility materials for *Red Tide Exposure and Quarterly Healthcare Use for Respiratory, Gastrointestinal, and Neurological Conditions Along Florida’s Gulf Coast, 2013–2023*.

## Download and run

- [Comprehensive public reproducibility ZIP](https://github.com/ma23ch/Red-Tide-and-Human-Health/blob/main/Red_Tide_Public_Reproducibility_Package.zip) — revised model code, prepared public-source environmental and population/geography inputs, model design, simulated verification examples, README, reviewer guide, data provenance and integrity manifest.
- [Reviewer guide](REVIEWER_GUIDE.md) — public checks, access-controlled verification and exploratory predictive extension.
- [Previous code-only reviewer-resolution archive](https://github.com/ma23ch/Red-Tide-and-Human-Health/blob/434b345b787f8a2c8754cbf36fd41234c7d67b99/Red_Tide_Public_Code_Reviewer_Resolution.zip).
- [Original frozen submission code archive](https://github.com/ma23ch/Red-Tide-and-Human-Health/blob/4c8ac80da6b43b798c2102400470520418f26eaf/Red%20Tide%20Project%20Code.zip). The archived revision remains the reference for the original manuscript analyses.

Archive SHA-256: `346b7e29ae9b4d85ea611a79df02c62e5b98e83e139ae49eb01dc4afb2290e61`.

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

## Verification status

Previously executed checks (December 16, 2026):

- 19 of 19 original and extension tests passed, including simulated examples and lag/leakage tests.
- 15 of 15 original manuscript table blocks matched and 16 original graphics rendered.
- 1,080 of 1,080 independent scalar prediction metric calculations matched the authorized reference (absolute tolerance 1e-6).
- Full refit covered 18 diagnosis/setting/shoreline cohorts: 13 of 14 parsed CSV outputs matched; the historical XGBoost seed-sensitivity file differed between versions.
- 20 of 20 model–seed pairs reproduced predictions and model bytes in repeated training within the verified environment.

On December 17, the frozen reference and all 15 table blocks were verified again with the authorized archive, and 42 private analytical panels were reconstructed and checked (18 association, 18 prediction, 6 respiratory hybrid). Only verification counts are disclosed here, not the protected files, small cells, outcomes or unpublished study-result values. Public ZIP assembly verified the 28 public-source table/audit schemas, removed local-path and source-workbook metadata where appropriate and checked the full package manifest. It did not rerun the historical full refit or the comprehensive 50-trial search.

## Code, data access, and interpretation

Public contents were constructed by allowlist. The complete original prepared study archive, health-derived ZIP-quarter counts, individual healthcare records, integrated health-response panels and prior-utilization features, fitted health models, row predictions, detailed health-derived numerical audits and unpublished study results are not distributed publicly. A separate private reproducibility bundle is available to authorized investigators through the approved data custodian workflow; no public access to those records is implied. Public copies of environmental data are attributed in `Data/DATA_SOURCES.md`.

The original XGBoost underperformed historical seasonal climatology. The new respiratory-only extension tests log seasonal expected-count offsets, ZIP-level features, strictly calendar-based lags, expanding validation, 50 parameter candidates and shrinkage including a zero-correction fallback. The 2022–2023 scores had already been inspected; these analyses are retrospective and exploratory, not an independent prospective forecast, and healthcare reporting-time availability is not established. The XGBoost 3.4.1 historical reference vs verified 3.1.3 cross-version seed difference remains an open reproducibility issue.

Use the original archived code for the original manuscript estimates and the comprehensive public version for the added methodology, public-source inputs and reproducibility workflow. Cite the identified repository commit and data providers.
