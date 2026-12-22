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

`revision/temperature_sensitivity_round2.py`: sensitivity of the binder selection to a ±3 °C shift of the design
pavement temperature and the binomial interval of the one-sided LOOCV coverage.
