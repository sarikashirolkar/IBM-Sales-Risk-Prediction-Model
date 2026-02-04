# IBM Sales Business Risk Prediction Model

This project predicts whether a sales transaction is **high risk** (`risk_flag = 1`) or **low risk** (`risk_flag = 0`) using historical tabular sales data.

It is designed for business risk use-cases where missing a risky transaction (false negative) is more costly than reviewing an extra safe one (false positive).

## What This Project Does

- Loads transactional data from CSV or Parquet.
- Cleans data (duplicate removal, target validation, missing value handling).
- Builds useful derived features (e.g., ratio features, large-amount flag).
- Handles mixed data types (numeric + categorical) using robust preprocessing.
- Trains:
  - **Baseline model**: Logistic Regression
  - **Advanced model**: Random Forest
- Evaluates with business-relevant metrics:
  - Precision
  - Recall
  - F1-score
  - PR-AUC (Average Precision)
- Optimizes classification threshold to prioritize high recall and minimize costly false negatives.

## Why Threshold Optimization Matters

In risk prediction, default threshold (`0.50`) is often not optimal.

This project tunes threshold using:

- A minimum recall target (default `0.85`)
- Weighted business cost:
  - `cost_fn` (false negative penalty, default `8.0`)
  - `cost_fp` (false positive penalty, default `1.0`)

This makes decisions aligned with business impact, not just model probability output.

## Project File

- `x.py` — complete end-to-end training + evaluation pipeline

## Requirements

Recommended Python: `3.9+`

Install required packages:

```bash
pip install pandas numpy scikit-learn
```

Optional if you read Parquet:

```bash
pip install pyarrow
```

## How to Run

```bash
python3 x.py --data-path /path/to/your/dataset.csv --target-col risk_flag
```

Example with options:

```bash
python3 x.py \
  --data-path ibm_sales_data.csv \
  --target-col risk_flag \
  --id-cols transaction_id customer_id \
  --min-recall 0.90 \
  --cost-fn 10 \
  --cost-fp 1 \
  --pr-curve-path pr_curve.csv
```

## Inputs Expected

Your dataset should contain:

- A binary target column (default: `risk_flag`)
- Transaction-level features (numeric and/or categorical)

The script automatically detects numeric and categorical columns from the data.

## Outputs

When run, the script prints:

- Dataset inspection summary
- Selected final model
- Chosen decision threshold
- Validation metrics at chosen threshold
- Test metrics at chosen threshold
- Top feature importance
- Business interpretation of threshold choice

It also saves:

- `pr_curve.csv` (precision-recall points for charting/reporting)

## Model Selection Logic

Both models are trained on the same processed data.

Final selection is based primarily on **validation business cost**, with tie-breakers:

1. Higher recall
2. Higher F1-score

This ensures the selected model better supports risk control objectives.

## Business-Friendly Interpretation

The final threshold is intentionally chosen to reduce missed high-risk records.  
In practical terms, the model is tuned to catch more risky transactions even if that means some extra manual reviews.

## Next Improvements (Optional)

- Add cross-validation and hyperparameter tuning.
- Add model explainability with SHAP for stakeholder transparency.
- Add calibration analysis for better probability reliability.
- Package as batch scoring pipeline for production use.
