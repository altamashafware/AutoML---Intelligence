# AutoML Intelligence

**A web application that takes a tabular dataset from upload to explained predictions.**

Built by **MTA Solutions** as a college machine learning project.

![Home page](screenshots/home.png)

## Overview

AutoML Intelligence automates the repetitive steps of a supervised machine learning project. A user uploads a CSV or Excel file, chooses the column to predict, and receives a model comparison, explanations, reliability warnings and predictions, without writing code.

## Features

- **Data analysis:** quality report, distributions, correlations, missing values and outliers
- **Model training:** compares 8 regression or 7 classification algorithms with cross-validation
- **Tuning:** optional grid or randomized search on the best model
- **Explainability:** permutation importance, SHAP summary and single-row explanations
- **Reliability warnings:** flags small data, class imbalance, possible overfitting and weak models
- **Predictions:** saved models, unseen-value warnings and CSV download
- **Accounts:** hashed passwords and a private workspace for each user
- **History:** reopen, delete or clear past experiments

## Tech stack

Python 3.11+, Flask, Pandas, NumPy, Scikit-learn, SHAP, Plotly, MySQL, Joblib, HTML, CSS and JavaScript.

## How it works

```
Upload → Quality check → Charts → Train/test split (80/20)
→ Preprocessing → Cross-validation → Best model → Explain → Predict
```

Preprocessing is fitted on training data only, to prevent leakage. The model is chosen by 5-fold cross-validation (macro F1 or RMSE), not by its test score.

## Screenshots

### Create account

![Create account page](screenshots/register.png)

### Workspace

![Workspace](screenshots/workspace.png)

### Data quality

![Data quality report](screenshots/data-quality.png)

### Exploratory data analysis

![Missing values and correlation](screenshots/chart1.png)

![Distributions and outliers](screenshots/chart2.png)

![Distributions and category charts](screenshots/chart3.png)

### Model results

![Model comparison and leaderboard](screenshots/result1.png)

![Radar chart and test scores](screenshots/result2.png)

![Confusion matrix and reliability risks](screenshots/result3.png)

### Explanations

![Feature importance and SHAP summary](screenshots/explanations.png)

### Prediction

![Prediction upload](screenshots/predict.png)

![Explained prediction and results](screenshots/predictions.png)

### Experiment history

![Experiment history](screenshots/history.png)

## Installation

```bash
git clone https://github.com/USERNAME/AutoML-Intelligence.git
cd AutoML-Intelligence
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### Database

1. Start MySQL and run `schema.sql` in MySQL Workbench.
2. Copy `.env.example` to `.env`.
3. Enter your own MySQL username and password in `.env`. Never commit this file.

### Run

```bash
python app.py
```

Open `http://127.0.0.1:5000`, click **Open workspace** and create an account.

## Usage

1. Upload a CSV or Excel file (up to 20 MB, at least 20 rows).
2. Review the quality report and charts.
3. Choose the target column and train.
4. Read the comparison, warnings and explanations.
5. Upload new rows as CSV and download the predictions.

## Testing

```bash
python test_app.py
```

Runs training, explanation and web-flow checks on generated sample data. If MySQL is configured, it also writes and then removes a test experiment.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Routes, accounts and access control |
| `ml.py` | Preprocessing, training, evaluation and prediction |
| `eda.py` | Charts and outlier notes |
| `extra.py` | Hyperparameter tuning and SHAP |
| `db.py`, `schema.sql` | MySQL access and tables |
| `templates/` | Home, login and workspace pages |
| `static/`, `team.json` | Team photos and details |
| `test_app.py` | Automated checks |
| `screenshots/` | Images used in this README |

## Limitations

- Supervised learning on tabular data only; no clustering or time-series forecasting
- No SMOTE, drift detection or choice of individual algorithms
- Large files are sampled to 50,000 rows
- Runs locally on the Flask development server; not ready for public deployment
- Charts and fonts need an internet connection

## Future scope

SMOTE, drift detection, feature and algorithm selection, background training with progress, login rate limiting and cloud deployment.

## Disclaimer

Predictions are estimates that should support, not replace, human judgement. Load only model files you trust.
