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
