# W3D1 — Linear Regression with Scikit-Learn

A reproducible regression practical using a real dataset bundled locally: the
Scikit-Learn Diabetes dataset (442 observations, 10 numeric features). The target
is a quantitative disease-progression measure one year after baseline. This is
a regression exercise, not a clinical prediction tool.

## What is included
- Ordinary least squares (`LinearRegression`) with printed intercept and coefficients
- Train/test evaluation: MSE, RMSE, MAE and R²
- Actual-vs-predicted and residual plots
- Ridge and Lasso comparison in a results table
- Optional MLflow experiment tracking
- Local CSV dataset; no download required

## Setup (Windows PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run
```powershell
python src/train.py
```
Outputs are written to `outputs/`: `model_comparison.csv`,
`predicted_vs_actual.png`, `residuals.png`, and `coefficients.csv`.

Optional MLflow tracking:
```powershell
pip install mlflow
python src/train.py --mlflow
mlflow ui
```
Then open the local MLflow UI URL printed by the command.

## Model notes
- A fixed 80/20 split and `random_state=42` make the run reproducible.
- Features are standardized inside a Pipeline for Ridge and Lasso.
- OLS is kept unscaled for a straightforward coefficient interpretation.
- Ridge/Lasso regularization strength (`alpha=1.0`) is a baseline, not a tuned optimum.
- Compare R² and error metrics on the same held-out test set. Lower MAE/RMSE/MSE
  is better; higher R² is better. R² may be negative on a poor model.

## Git tasks
Replace `YOUR_NAME` with your GitHub username/name:
```bash
git checkout -b feat/aiml-W3-YOUR_NAME
git add .
git commit -m "feat: add linear regression training and dataset"
git add outputs README.md
git commit -m "feat: linear regression — train, evaluate, compare"
git push -u origin feat/aiml-W3-YOUR_NAME
```
The project does not push automatically. Run these commands from your cloned public
repository after copying this project folder into it.
