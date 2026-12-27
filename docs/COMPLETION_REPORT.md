# Completion report

AutoDS 1.0.0, 27 December 2026. Current test results: [GitHub Actions](https://github.com/drdanach2018-crypto/DSRepo/actions).

## Implemented

All 18 requested modules: upload and profiling; exploratory analysis; interactive charts; cleaning and preprocessing; variable-type detection; task detection; classification and regression; clustering; time-series forecasting; AutoML; algorithm selection and tuning; model comparison; explainability (permutation importance and SHAP); saved models; prediction on new data; drift detection; automated reports; export to PDF, HTML, CSV and Excel. A command line offers the same workflow without a browser.

## Tested

| Dataset | Kind of data | Task found automatically | Result |
|---|---|---|---|
| `customer_churn.csv` (synthetic) | Mixed, dates, dirty text | Classification of `churn` | ROC AUC 0.809 on held-out rows; guessing gives 0.500 |
| `house_prices.csv` (synthetic) | Mixed, outliers, gaps | Regression of `price` | R² 0.89 on held-out rows (Fast effort) |
| `iris.csv` | Numeric, three classes | Classification of `species` | Macro F1 0.93 on held-out rows (Fast effort) |
| `diabetes_study.xlsx` | Numeric, Excel | Regression of `disease_progression` | R² 0.46 on held-out rows (Fast effort) |
| `shopper_segments.csv` (synthetic) | Numeric, no target | Clustering | The 4 hidden groups were found |
| `monthly_sales.csv` (synthetic) | Time series | Forecasting | SARIMA, 53% lower error than repeating last year |

- 139 automated tests cover file formats, type detection, preprocessing, all task types, SHAP accuracy for every algorithm, reports, the command line and every app page.
- The complete workflow was driven in a real browser: upload, train, explain, save, predict, drift, and all five report downloads.
- Unseen data: 400 new customers were scored. A second new file that includes the answers gave ROC AUC 0.770.
- Saved models were reloaded in a separate process and gave identical predictions.
- Purely random data, unstructured data, leaking features and very small files were tested to confirm that AutoDS warns or refuses.

## Remaining limitations

- Supervised training samples at most 50,000 rows, and data must fit in memory.
- There is no login. Everyone who can open an installation shares its model library.
- Forecasts use only the series' own history and are recalculated rather than saved as model files.
- Text is handled with word frequencies. Images, audio and deep learning are out of scope.
- Automatic checks cannot find every leak or bias, so someone who knows the data should review the target and features.
