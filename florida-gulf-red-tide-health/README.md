# Florida Gulf Coast red tide and health

Analysis code for the study of red tide exposure and quarterly respiratory, gastrointestinal, and neurological healthcare use along Florida’s Gulf Coast, 2013–2023. The workflows fit distributed lag nonlinear models (DLNMs) and Poisson XGBoost models for emergency department and inpatient outcomes within 5, 10, and 20 km of the Gulf shoreline.

## Repository layout

| Path | Contents |
| --- | --- |
| [Respiratory_Four_Models_392_Spyder](Respiratory_Four_Models_392_Spyder/) | Respiratory model scripts, source preparation, geography tools, figure scripts, and blank input templates |
| [GI_Neurological_Models_Spyder](GI_Neurological_Models_Spyder/) | Gastrointestinal and neurological models, input assembly, figures, and tables |
| [Red_Tide_Manuscript_Figures_Spyder](Red_Tide_Manuscript_Figures_Spyder/) | Manuscript figure scripts that combine saved model outputs |
| [Package_Final_Spyder_Runs_Spyder.py](Package_Final_Spyder_Runs_Spyder.py) | Packages completed model runs for local analysis and figure generation |
| [Red_Tide_ML_Spyder.py](Red_Tide_ML_Spyder.py) | Earlier ZIP-quarter inventory and modeling workflow |

## Run locally

1. Create a Python environment for Spyder. The source package used Python 3.12. Install the respiratory dependencies from the repository root.

   ```bash
   python -m pip install -r Respiratory_Four_Models_392_Spyder/Code/requirements.txt
   ```

2. Set `RED_TIDE_DATA_ROOT` to the local project Data folder containing the original inputs. Restart Spyder after changing the environment variable. The portable default is a folder named `Red Tide/Data` under your home directory.
3. Use the run notes for the [respiratory models](Respiratory_Four_Models_392_Spyder/Code/START_HERE.txt), [GI and neurological models](GI_Neurological_Models_Spyder/START_HERE.txt), and [manuscript figures](Red_Tide_Manuscript_Figures_Spyder/START_HERE.txt). Select the corresponding model script in Spyder and run it after configuring the inputs.

## Data and reproducibility

The study’s AHCA source and derived health tables, manuscript drafts, and model outputs are retained outside this repository. Run the original analyses only in the project’s approved data environment. The run notes describe the inputs required for each workflow.

Obtain prepared environmental inputs and the shoreline geometry from the original project package. The respiratory shoreline rebuild expects `Florida_Gulf_Shoreline.geojson` beside the scripts in `Respiratory_Four_Models_392_Spyder/Code/`. The original prepared-data workflows also use local cohort and weather tables. CSV files in `Input_Templates` contain headers only.
