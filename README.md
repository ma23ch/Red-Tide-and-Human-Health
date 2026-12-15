# Red tide and quarterly healthcare use along Florida’s Gulf Coast

This repository accompanies the manuscript *Red Tide Exposure and Quarterly Healthcare Use for Respiratory, Gastrointestinal, and Neurological Conditions Along Florida’s Gulf Coast, 2013–2023*. The study examines how bloom intensity in the current and preceding quarters relates to healthcare use and whether bloom measurements improve retrospective prediction.

## Download and run

1. Download and extract the [submission code archive](https://github.com/ma23ch/Red-Tide-and-Human-Health/blob/4c8ac80da6b43b798c2102400470520418f26eaf/Red%20Tide%20Project%20Code.zip). The link points to the exact code version prepared for submission.
2. Open the extracted folder `Red-Tide-and-Human-Health`. The analysis entry point is `manuscript/run.py`.
3. Follow the [reviewer guide](REVIEWER_GUIDE.md) to set up Python and run the synthetic example, graphical abstract, and automated tests. These three checks run without hospital records.

## What the archive contains

- Distributed lag nonlinear models (DLNMs) and generalized additive models (GAMs) for quarterly associations.
- Historical seasonal rates, Poisson GAMs, and XGBoost for retrospective prediction, with temporal validation and sensitivity analyses.
- Scripts for the graphical abstract, Figures 2–8, supplementary figures, and editable manuscript tables. Figure 1 was prepared separately in GIS.
- Run instructions, fixed software versions, a synthetic example, and tests. The archive’s `manuscript/METHODS.md` describes the inputs for a full run. The archive’s `manuscript/OUTPUTS.md` maps figures and tables to the code.

## Code and data availability

The archive provides code and simulated inputs for the public example. Replicating the study estimates requires the authorized analysis archive. Access to hospital records and release of derived health data require authorization from the data custodian.

When citing the code, include the manuscript citation and use the download link above to identify the version used.
