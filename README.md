# Intelligent AutoDS Platform

AutoDS is a web app that takes a table it has never seen and does the data scientist's job on it: it works out what each column means, explores and cleans the data, decides which analysis fits, trains and tests models, explains them, and scores new files. It also says so when a model is **not** justified.

![Model comparison in AutoDS](docs/screenshots/11-train-result.png)

**New here?** Open the illustrated guide: [`docs/AutoDS_User_Guide.pptx`](docs/AutoDS_User_Guide.pptx).

## Quick start

You need Python 3.12 or 3.13.

```bash
git clone https://github.com/drdanach2018-crypto/DSRepo.git
cd DSRepo
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at <http://localhost:8501>. Choose **Try a sample**, press **Analyse this sample**, then **Run the full analysis**.

## What it does

| Area | What you get |
|---|---|
| Upload | CSV, TSV, TXT, Excel, JSON, JSON Lines and Parquet, with delimiter and encoding detected |
| Profiling | Numeric, categorical, boolean, date, text, identifier, constant and empty columns; gaps, duplicates, outliers and skew |
| Exploration | Summaries, distributions, scatter plots, correlation, and ranked relationships across mixed types with corrected p-values |
| Cleaning | Hidden missing values, numbers stored as text, inconsistent spellings, duplicates, unusable columns; every step is logged |
| Preprocessing | Imputation with missing flags, outlier clipping, power transforms, scaling, one-hot and target encoding, date parts, TF-IDF |
| Task detection | Classification, regression, clustering, forecasting, or exploration only, with reasons |
| AutoML | Up to seven algorithms chosen by data size and shape, cross-validation, and random hyperparameter search |
| Evaluation | Held-out metrics with a 95% interval, a naive baseline, and an overfitting diagnosis |
| Explanation | Permutation importance, SHAP values overall and for single rows, and dependence curves |
| Clustering | K-means, Gaussian mixture and Ward, compared by silhouette and checked against shuffled data and for stability |
| Forecasting | Seasonal naive, drift, exponential smoothing, SARIMA and a lag forest, ranked by rolling backtests |
| Reuse | Signed model files that include preprocessing, column checks for new data, prediction, and drift detection |
| Reports | HTML, PDF, Excel, CSV (ZIP) and all charts as PNG |

### When it says no

AutoDS refuses or warns when there are fewer than 50 labelled rows, when a class is too rare, when a target has one value, when a feature seems to leak the answer, when a model does not reliably beat a naive guess, when clusters are no better than those in shuffled data, and when dates are too irregular to forecast.

## Command line

```bash
python -m autods run sample_data/customer_churn.csv --target churn --out results
python -m autods predict results/model.autods sample_data/customer_churn_new.csv --drift --out predictions.csv
```

`run` writes `report.html`, `report.pdf`, `results.xlsx` and, for supervised and clustering tasks, `model.autods`. The target is optional.

## Project layout

```
app.py                  Web app entry point and navigation
frontend/               Streamlit pages and shared session state
autods/
  config.py             Every threshold and rule of thumb, in one place
  backend/              Workflow orchestration, shared by the app, command line and tests
  data/                 Loading, type detection, profiling, cleaning, preprocessing
  analysis/             Exploratory statistics and task detection
  ml/                   AutoML, evaluation, SHAP, clustering, forecasting, persistence, prediction, drift
  viz/                  Plotly charts for the app, Matplotlib charts for reports
  reporting/            Report content and HTML, PDF, Excel and CSV export
  utils/                Formatting and naming helpers
sample_data/            Demo datasets
scripts/                Rebuild the sample data, screenshots and user guide
tests/                  Automated tests
docs/                   User guide and screenshots
```

## How it avoids fooling you

- Imputation, scaling and encoding are fitted inside each cross-validation fold, on training rows only.
- The winning model is chosen by cross-validation. The 20% held-out rows are scored once, for that winner.
- If an identifier such as `patient_id` repeats, all its rows stay on one side of the split. You can also choose to train on the past and test on the future.
- Drift is flagged only when a change is both large and statistically significant.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover numeric, categorical, mixed, text and date data, all four task types, every app page, model reloading in a separate process, and prediction on files that were not used in training. GitHub Actions runs them on Python 3.12 and 3.13 for every push and pull request, and also starts the real app.

## Deployment

**Docker**

```bash
docker build -t autods .
docker run -p 8501:8501 -v autods-models:/data/models -e AUTODS_SIGNING_KEY="$(openssl rand -hex 32)" autods
```

Keep the same signing key between runs, or models saved earlier will be refused.

**Streamlit Community Cloud**: create an app from this repository with `app.py` as the main file, and set `AUTODS_SIGNING_KEY` in the app's secrets. Its disk is temporary, so download the models you want to keep.

The app has no login, and everyone who can open it shares one model library. Put it behind your own sign-in before using confidential data.

| Variable | Purpose | Default |
|---|---|---|
| `AUTODS_MODEL_DIR` | Where saved models are kept | `~/.autods/models` |
| `AUTODS_SIGNING_KEY` | Secret that signs model files; share it between installations that exchange models | random, created on first use |
| `AUTODS_JOBS` | Worker processes for training | up to 4 |

## Model files and safety

A model file is a Python pickle, which can run code when opened. AutoDS signs each file and checks the signature first, so files from another installation or changed files are refused. A model file also contains up to 5,000 training rows for drift detection, so treat it as confidential if the data is.

## Limitations

- Supervised training uses at most 50,000 rows (a random sample beyond that), and everything must fit in memory.
- No deep learning, image or audio data. Text columns use word frequencies, not language models.
- Forecasts use the series' own history only. They are recomputed rather than saved as model files.
- Numbers alone cannot reveal every leak or bias. Someone who knows the data should review the target, features and split.

## Troubleshooting

| Problem | Solution |
|---|---|
| `No matching distribution found` during installation | Check that `python --version` shows 3.12 or 3.13 |
| Port 8501 is in use | `streamlit run app.py --server.port 8502` |
| Training is slow | Choose the **Fast** effort, or raise `AUTODS_JOBS` |
| "Saved by a different AutoDS installation" | Set the same `AUTODS_SIGNING_KEY` on both sides |
| A column has the wrong type | Rename it or fix its values in the source file; at least 95% of values must parse |
| Upload is refused above 200 MB | Raise `maxUploadSize` in `.streamlit/config.toml` |

## Data sources

`iris.csv` and `diabetes_study.xlsx` are the public datasets that ship with scikit-learn. The customer, housing, sales and shopper files are synthetic and are produced by `scripts/make_sample_data.py`.
