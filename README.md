# Data-driven modelling of asphalt concrete rutting (ICAIIT paper code)

Code and data for the paper "Data-Driven Modelling of Asphalt Concrete Rutting from Wheel-Tracking Tests and an Algorithm for Climate-Based Binder Selection".

`rutmodel.py` reproduces all numbers in the paper:

1. fits the power-law, logarithmic and Tseng–Lytton rut-growth models to 18 wheel-tracking curves (`data/rut_curves.xlsx`, sheet "Egri chiziqlar") and checks shortened-test prediction (fit N ≤ 5000, predict N = 10 000);
2. detects rut-development stages by two-breakpoint segmented regression;
3. compares the log-linear model, linear regression and random forest for final rut depth by leave-one-out cross-validation;
4. runs the binder selection algorithm for air temperatures of 40–46 °C.

Requirements: Python 3.10+, numpy, scipy, scikit-learn, openpyxl.

    pip install numpy scipy scikit-learn openpyxl
    python rutmodel.py

Results are written to `results.json`.

## Revision 1 (v1.1)

Analyses added after peer review (ICAIIT paper 61): nested log-linear models compared by AICc,
leave-one-out and grouped (leave-one-mixture–binder-combination-out) cross-validation; baselines
(linear regression, random forest, monotone histogram gradient boosting, Gaussian process);
Student-t prediction intervals and their LOOCV coverage; Tobit sensitivity for the censored value;
segmented regression with 0/1/2 breakpoints chosen by BIC and bootstrap breakpoint intervals;
binder selection using the SHRP pavement-temperature model and the upper 90 % prediction bound.

Code and recorded outputs: `revision/`. Environment: Python 3.13.18, NumPy 2.5.3, pandas 3.0.5,
SciPy 1.18.1, scikit-learn 1.9.1; random seed 0.

## Revision 2 (v1.2)

The values were checked against the original test sheets; the PMB 40 values are taken from the thesis tables.

- `data/rut_curves.xlsx`: aggregate labels corrected (type B at 50 and 60 C and type V were interchanged between dolomite and granite); readings unchanged.
- `data/final_rut_depth.csv`: data set II, 21 values with their sources. It replaces the 27 values used in v1.0 and v1.1.
- `revision/final_model_round2.py`: selected model, prediction bounds, leave-one-out errors and binder selection with a +/-3 C temperature shift.
- `revision/revision2_analysis.ipynb`: model comparison, intervals, Tobit fit and figures with recorded outputs.
- `revision/revision_analysis.ipynb`: round 1 analysis; its final rut-depth part is superseded, its rut-growth part is still valid.

## Revision 3 (v1.3, v1.4)

- `data/observations_round3.csv`: all 27 observations of the first version next to the revised values, with status (used, censored, excluded), source, value type and parallel readings.
- `data/field_temperatures.csv`: air and pavement temperature maxima of the 14 regions (data set III).
- `revision/round3_analysis.py`: grouped cross-validation without the type V fold, whose coefficient is not identifiable; RMSE, MAE, MAPE and R2 for all models; results by fold; check of the PMB 40 values; deterministic temperature scenarios of +/-3 and +/-6.6 C. It replaces the seven-fold grouped errors in `revision/revision2_analysis.ipynb`, where the type V coefficient was silently set to zero.
- PMB 40 values of types A and B at 50 and 60 C follow Table 2.17 of the thesis. Figures 2.21-2.23 of the thesis and versions v1.0-v1.2 of this repository give them interchanged. The selected model pools types A and B, so its coefficients, leave-one-out errors, bounds and recommendations are the same in both cases; the errors of the models with a type B term and all grouped errors differ. `revision2_analysis.ipynb` was run with the earlier assignment.

Run: `python revision/round3_analysis.py`

v1.4 adds the supplementary file of the paper (`supplementary/`): photographs of the field and laboratory tests and Tables S1-S4. Data and code are the same as in v1.3.
