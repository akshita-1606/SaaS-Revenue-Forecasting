# RevenueIQ – SaaS Subscription Revenue & Usage Forecasting

RevenueIQ is a beginner-friendly Streamlit dashboard for estimating next-month recurring revenue (MRR) from subscription and usage information. It compares Ridge Regression, Lasso Regression, and Support Vector Regression (SVR).

> **Dataset note:** The included data is generated locally by this project. It is synthetic and contains no real customer personal information. It demonstrates a plausible relationship, not a claim about a real business.

## Problem and objectives

SaaS revenue can vary with subscription fees, product usage, seat utilization, support needs, payment delays, and the previous month's revenue. This project:

1. Generates a dataset with at least 1,000 customer-month records.
2. Cleans and encodes the input features using Scikit-learn pipelines.
3. Trains and compares three regression models on a chronological holdout.
4. Estimates next-month revenue using a trained model.
5. Presents model coefficients and permutation importance as interpretation aids.

## Technologies

Python 3, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Streamlit, and Joblib.

## Dataset

`data/saas_subscription_data.csv` has one row per customer and month:

| Column | Meaning |
|---|---|
| `customer_id` | Generated, non-personal customer label |
| `month` | Month of the usage and subscription observation |
| `subscription_plan` | Starter, Growth, Business, or Enterprise |
| `monthly_fee` | Subscription fee for that month |
| `api_calls` | API calls during the month |
| `active_users` | Active seats/users during the month |
| `total_seats` | Seats purchased |
| `seat_utilization` | Percentage of purchased seats being used |
| `support_tickets` | Support tickets during the month |
| `previous_month_revenue` | Prior month's revenue |
| `payment_delay_days` | Payment delay in days |
| `next_month_revenue` | Regression target |

The generator adds small amounts of missing feature data and random noise. The target is always present so rows can be used for supervised training.

## How the machine-learning process works

Regression estimates a numeric value. Here, the inputs are subscription and usage features and the output is `next_month_revenue`.

### Ridge Regression

Ridge adds an L2 penalty (the sum of squared coefficients) to the model's training objective. This discourages excessively large coefficients and can make a model more stable when inputs are related. Ridge usually reduces coefficients but does not normally make them exactly zero.

### Lasso Regression

Lasso adds an L1 penalty (the sum of absolute coefficient values). It can shrink some coefficients exactly to zero, which can make the fitted model simpler. A zero coefficient is a model result, not proof that the feature is never relevant.

### Support Vector Regression (SVR)

SVR predicts continuous values by fitting within a tolerance around the observations. The RBF kernel allows a nonlinear relationship. Input numeric features are scaled within the pipeline before SVR is trained.

### Preprocessing and temporal validation

- Numeric missing values are filled with the training-set median and scaled with `StandardScaler`.
- Missing plan values are filled with the training-set most frequent plan and encoded with `OneHotEncoder`.
- Each model is a Scikit-learn `Pipeline`, so preprocessing is fit only on training rows. This prevents preprocessing leakage.
- The newest three complete months are held out. All customers observed in a month are assigned to the same side of the split. Historical rows train the models; later rows evaluate them. The month is not used as a model feature.
- Customer IDs are not model features because they are labels, not measured subscription behavior.

## Evaluation and interpretation

The comparison reports:

- **MAE (Mean Absolute Error):** average absolute prediction error, in dollars.
- **MSE (Mean Squared Error):** average squared error; larger misses are penalized more.
- **RMSE (Root Mean Squared Error):** square root of MSE, in dollars. The lowest validation RMSE selects the dashboard's default model.
- **R²:** compares fit against predicting the target's mean. It can be negative on a difficult holdout.

Ridge and Lasso show signed, transformed-feature coefficients. SVR uses permutation importance, estimating how validation error changes when a feature column is shuffled. Coefficients and importance describe associations used by the fitted model; they do **not** establish causation.

## Project structure

```text
saas-revenue-forecasting/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── saas_subscription_data.csv  # Generated on first launch
│   └── sample_evaluation_predictions.csv  # Validation predictions for all models
├── models/
│   └── trained_models/             # Fitted pipelines are saved here
├── src/
│   ├── app_utils.py
│   ├── data_generator.py
│   ├── evaluation.py
│   ├── preprocessing.py
│   └── train_model.py
├── pages/
│   ├── 1_Dataset_Explorer.py
│   ├── 2_Model_Training.py
│   ├── 3_Revenue_Prediction.py
│   ├── 4_Model_Comparison.py
│   └── 5_Revenue_Insights.py
├── assets/style.css
└── tests/test_project.py
```

## Run in VS Code on Windows

1. Open this folder in VS Code.
2. Open **Terminal → New Terminal**.
3. (Recommended) Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

4. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

5. Start RevenueIQ:

   ```powershell
   python -m streamlit run app.py
   ```

On first launch the app creates the dataset CSV if it is missing, trains all three models, writes their chronological validation predictions to `data/sample_evaluation_predictions.csv`, and saves the fitted pipelines to `models/trained_models/`. The project needs no API key or network connection after packages are installed.

## What each Python file does

- `app.py`: Home dashboard and summary metrics.
- `src/data_generator.py`: Generates the reproducible synthetic CSV.
- `src/preprocessing.py`: Validates/loads data and builds imputation, encoding, and scaling steps.
- `src/train_model.py`: Makes a time-aware split, trains each pipeline, compares them, and saves fitted models.
- `src/evaluation.py`: Calculates metrics and feature interpretation data.
- `src/app_utils.py`: Shares cached data/model loading and chart helpers across pages.
- `pages/1_Dataset_Explorer.py`: Filters, previews, describes, and downloads data.
- `pages/2_Model_Training.py`: Retrains models and displays validation charts/metrics.
- `pages/3_Revenue_Prediction.py`: Validates form inputs and predicts with a fitted pipeline.
- `pages/4_Model_Comparison.py`: Compares the three models.
- `pages/5_Revenue_Insights.py`: Displays model importance and correlations.

## How data travels through the app

`data_generator.py` creates the CSV → `preprocessing.py` checks columns and builds leakage-safe preprocessing → `train_model.py` fits Ridge, Lasso, and SVR on earlier months and evaluates later months → Streamlit pages display data and metrics → the prediction page sends new form values through the selected fitted pipeline to estimate next-month MRR.

## Demonstration outline

1. Start the app and introduce the revenue forecasting problem.
2. Open **Dataset Explorer** and show the records, missing values, filters, and CSV download.
3. Open **Model Training** and explain why the newest months are held out.
4. Compare validation MAE, RMSE, and R² on **Model Comparison**.
5. Enter valid subscription details in **Revenue Prediction** and discuss the predicted estimate and change from the prior month.
6. End on **Revenue Insights**, noting that importance and correlation are not causal proof.

## Testing

Run the focused automated tests from the project directory:

```powershell
python -m unittest discover -s tests -v
```

The tests cover synthetic data generation, missing values, chronological separation, training/evaluation of all three models, and a sample prediction through each fitted pipeline. The UI also provides a working CSV download and interactive navigation through Streamlit's page menu.

## Screenshots

To add screenshots for a report, run the app, capture the Home dashboard and one example from each page, and save the image files in a `screenshots/` folder. Add them here with Markdown image links, for example `![Home dashboard](screenshots/home.png)`.

## Limitations and future scope

- Synthetic data cannot establish real-world forecasting performance.
- The dataset has a limited number of customers and months and does not model churn, contract changes, seasonality, or macroeconomic events in depth.
- Validation uses a chronological holdout, but production systems should validate across multiple rolling time windows and monitor model drift.
- Feature relationships are predictive, not causal.
- Future improvements could use a real, privacy-reviewed dataset, rolling-origin evaluation, prediction intervals, and retraining based on monitored data quality.

## Viva questions and answers

1. **What is the goal of the project?** — To estimate a customer's next-month recurring revenue from subscription and usage information.
2. **What is regression?** — A supervised-learning task that predicts a numeric value.
3. **What is the target variable?** — `next_month_revenue`.
4. **Why is this data synthetic?** — It makes the project reproducible without exposing real customer information or requiring external data.
5. **What does MRR mean?** — Monthly recurring revenue: recurring subscription revenue expressed per month.
6. **Why remove `customer_id` from model features?** — It is an identifier, not a measured behavior; using it can encourage memorization.
7. **What is preprocessing?** — Preparing raw inputs, including filling missing values, encoding categories, and scaling numbers.
8. **Why fill missing numeric values?** — Most estimators cannot train directly when feature values are missing.
9. **Why use a median imputer?** — The median is simple and less affected by extreme values than the mean.
10. **Why encode subscription plan?** — Most estimators need numeric representations rather than raw text labels.
11. **What is StandardScaler?** — It centers a numeric feature and scales it to roughly unit variance based on training data.
12. **What is data leakage?** — When information from evaluation/future data improperly influences training.
13. **How does the project reduce temporal leakage?** — It trains on earlier complete months and evaluates on newer months, keeping each month together.
14. **What is Ridge Regression?** — Linear regression with an L2 penalty that discourages large coefficients.
15. **What does L2 mean?** — The penalty is based on the sum of squared coefficient values.
16. **What is Lasso Regression?** — Linear regression with an L1 penalty that can drive some coefficients to zero.
17. **What does L1 mean?** — The penalty is based on the sum of absolute coefficient values.
18. **What is SVR?** — Support Vector Regression, a method for predicting continuous numeric outputs.
19. **Why use an RBF kernel?** — It lets SVR represent some nonlinear relationships without manually adding nonlinear features.
20. **What is MAE?** — The average absolute prediction error; it is easy to interpret in the target's units.
21. **What is MSE?** — The average squared error; large errors count more heavily.
22. **What is RMSE?** — The square root of MSE, making the error unit the same as the target.
23. **What is R²?** — A score comparing model predictions with a simple mean-target baseline; it may be below zero.
24. **What does permutation importance show?** — How much a model's validation performance changes when one input column is shuffled.
25. **Does feature importance prove causation?** — No. It describes predictive patterns in the available data, not the effect of an intervention.
