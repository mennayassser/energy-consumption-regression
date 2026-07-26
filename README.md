# Energy Consumption Regression

Predicting household energy consumption from features like square footage, occupants, appliances used, and average temperature — implemented two ways:

1. **From scratch** — simple and multiple linear regression with gradient descent, no ML libraries
2. **With scikit-learn** — polynomial regression (degrees 1–10), used to test whether a higher-capacity model actually generalizes better

## Notebooks

| Notebook | Description |
|---|---|
| [`01_linear_regression_from_scratch.ipynb`]([notebooks/linear_regression_from_scratch.ipynb](https://github.com/mennayassser/energy-consumption-regression/blob/d878abe7f40a4d855e4a826f747452792708629a/linear%20regression/linear%20regression%20from%20scratch.ipynb)) | Gradient descent linear regression built from scratch (NumPy only). Tunes learning rate and epochs per feature, compares simple vs. multiple regression across feature combinations. |
| [`02_polynomial_regression.ipynb`]([notebooks/polynomial_regression.ipynb](https://github.com/mennayassser/energy-consumption-regression/blob/d878abe7f40a4d855e4a826f747452792708629a/polynomial%20regression/polynomial%20regression.ipynb)) | Polynomial regression (degree 1–10) using scikit-learn, with train/test split, to study overfitting as model complexity increases. |

## Dataset

`assignment1dataset.csv` with columns: `Square Footage`, `Number of Occupants`, `Appliances Used`, `Average Temperature`, `Energy Consumption`. Place the CSV in a `data/` folder at the repo root before running the notebooks (not included here — add your own or a synthetic equivalent).

## Key Results

**From-scratch linear regression:**

| Model | Features | MSE |
|---|---|---|
| Simple LR | Square Footage | 347,708.84 |
| Simple LR | Number of Occupants | 760,853.12 |
| Simple LR | Appliances Used | 785,062.79 |
| Simple LR | Average Temperature | 869,167.22 |
| Simple LR | Appliances × Occupants (engineered) | 719,958.85 |
| Multiple LR | Footage & Occupants | 253,629.60 |
| Multiple LR | Footage & Appliances | 256,772.63 |
| Multiple LR | Occupants & Temperature | 759,495.59 |
| **Multiple LR** | **Footage, Occupants & Appliances** | **167,048.80** |

Best single feature: Square Footage (correlation 0.77 with energy consumption). Best overall model: multiple regression on Footage + Occupants + Appliances. Multiple regression consistently beat simple regression.

**Polynomial regression (scikit-learn):**

| Degree | Train MSE | Test MSE |
|---|---|---|
| 1 | 166,767.52 | **170,679.16** |
| 5 | 163,301.72 | 171,157.52 |
| 10 | 159,903.74 | 176,342.69 |

Training error drops steadily as degree increases, but test error rises after degree 1 — the simplest model generalized best. Full table in the notebook.

## Setup

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

## Tech Stack

Python, NumPy, pandas, scikit-learn, Matplotlib
