# Red tide and quarterly healthcare use along Florida’s Gulf Coast

Companion code for *Red Tide Exposure and Quarterly Healthcare Use for Respiratory, Gastrointestinal, and Neurological Conditions Along Florida’s Gulf Coast, 2013–2023*.

## Download and run

- [Original frozen submission code archive](https://github.com/ma23ch/Red-Tide-and-Human-Health/blob/4c8ac80da6b43b798c2102400470520418f26eaf/Red%20Tide%20Project%20Code.zip). This archived revision remains the reference for previously reported manuscript estimates.
- [Reviewer-resolution code archive](Red_Tide_Public_Code_Reviewer_Resolution.zip). Extract it and open the `Red-Tide-and-Human-Health` directory.
- [Reviewer guide](REVIEWER_GUIDE.md): separate the public synthetic checks, authorized reference audit and exploratory respiratory prediction extension.

The revised archive provides one entry point, `manuscript/review.py`, plus the unchanged original manuscript reference workflow. The default public mode runs simulated examples, original tests and hybrid tests, without hospital records. Authorized runs reconstruct and independently score original models and explicitly report version-dependent seed sensitivity. The respiratory extension uses seasonal baseline offsets, ZIP-level features, chronological lags, expanding validation, shrinkage, and stronger persistence benchmarks. It is exploratory and must not be interpreted as an independent prospective validation.

## Verification status (December 16, 2026)

- 19 of 19 original and extension tests passed; the public synthetic exercises completed.
- All 15 original table blocks matched; all 16 original graphics rendered.
- The authorized prepared-data audit matched all 1,080 independently recomputed prediction metric checks (absolute tolerance 1e-6).
- The full-study refit covered 18 diagnosis/setting/shoreline combinations: 13 of 14 parsed CSV outputs matched exactly. The remaining XGBoost seed-sensitivity file differed between the historical and verified environments. In repeated training within the verified environment, all 20 model–seed pairs reproduced model bytes and predictions exactly.
- Healthcare data and verification evidence remain in controlled storage. The code audit verifies the prepared analytic data and reproduced estimates, not independent re-extraction of restricted source records or reporting-time availability.

Reviewer-resolution ZIP SHA-256: `34317495bb841111bbeafef1fd233f5ede03596ea70e8a22071530fc38ee68ea`.

## Code and data availability

Only code, simulated inputs, blank templates, reference hashes and already published rounded summary values are provided. Replicating the study requires authorized access to the original prepared study archive. Access to hospital records and publication of derived data require custodian authorization. Keep all study inputs, fitted models and generated study outputs in approved storage, outside the code repository.

Use the original archive for published reference estimates and the revised code archive for the additional checks and exploratory models. Cite the manuscript and identified repository commit.
