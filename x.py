from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class ModelResult:
    name: str
    model: Pipeline
    threshold: float
    val_metrics: Dict[str, float]
    test_metrics: Dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="IBM Sales Business Risk Prediction (binary classification)."
    )
    parser.add_argument("--data-path", type=str, required=True, help="Path to CSV/Parquet dataset.")
    parser.add_argument("--target-col", type=str, default="risk_flag", help="Target column.")
    parser.add_argument("--id-cols", type=str, nargs="*", default=[], help="Identifier columns to drop.")
    parser.add_argument("--test-size", type=float, default=0.20, help="Test split ratio.")
    parser.add_argument("--val-size", type=float, default=0.20, help="Validation split ratio from train.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument("--min-recall", type=float, default=0.85, help="Recall floor for threshold tuning.")
    parser.add_argument("--cost-fn", type=float, default=8.0, help="Cost weight for false negatives.")
    parser.add_argument("--cost-fp", type=float, default=1.0, help="Cost weight for false positives.")
    parser.add_argument("--pr-curve-path", type=str, default="pr_curve.csv", help="PR curve output CSV.")
    return parser.parse_args()


def load_dataset(data_path: str) -> pd.DataFrame:
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)

    raise ValueError("Supported file formats: .csv, .parquet, .pq")


def inspect_dataset(df: pd.DataFrame, target_col: str) -> None:
    print("\n=== DATASET INSPECTION ===")
    print(f"Shape: {df.shape}")
    print("\nDtypes:")
    print(df.dtypes.value_counts())
    print("\nMissing values (top 15):")
    print(df.isna().sum().sort_values(ascending=False).head(15))
    if target_col in df.columns:
        print("\nTarget distribution:")
        print(df[target_col].value_counts(dropna=False, normalize=True))


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    numeric_cols = out.select_dtypes(include=[np.number]).columns.tolist()
    out["num_missing_count"] = out.isna().sum(axis=1)
    out["num_zero_count"] = (out[numeric_cols] == 0).sum(axis=1) if numeric_cols else 0

    pairs = [
        ("transaction_amount", "credit_limit", "amount_to_limit_ratio"),
        ("discount_amount", "transaction_amount", "discount_to_amount_ratio"),
        ("quantity", "unit_price", "estimated_total_value"),
    ]
    for num, den, feature_name in pairs:
        if num in out.columns and den in out.columns:
            denom = out[den].replace(0, np.nan)
            out[feature_name] = out[num] / denom

    if "transaction_amount" in out.columns:
        p99 = out["transaction_amount"].quantile(0.99)
        out["large_amount_flag"] = (out["transaction_amount"] >= p99).astype(int)

    return out


def clean_dataset(df: pd.DataFrame, target_col: str, id_cols: List[str]) -> pd.DataFrame:
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates()

    for col in id_cols:
        if col in cleaned.columns:
            cleaned = cleaned.drop(columns=[col])

    cleaned[target_col] = pd.to_numeric(cleaned[target_col], errors="coerce")
    cleaned = cleaned.dropna(subset=[target_col])
    cleaned[target_col] = cleaned[target_col].astype(int)
    cleaned = cleaned[cleaned[target_col].isin([0, 1])]

    return cleaned


def get_feature_columns(df: pd.DataFrame, target_col: str) -> Tuple[List[str], List[str]]:
    feature_df = df.drop(columns=[target_col])
    numeric_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in feature_df.columns if c not in numeric_cols]
    return numeric_cols, categorical_cols


def build_preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ]
    )


def build_models(preprocessor: ColumnTransformer, random_state: int) -> Dict[str, Pipeline]:
    models = {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1200,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=500,
                        max_depth=None,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }
    return models


def evaluate_threshold(y_true: pd.Series, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "threshold": threshold,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }


def optimize_threshold(
    y_true: pd.Series,
    y_prob: np.ndarray,
    min_recall: float,
    cost_fn: float,
    cost_fp: float,
) -> Dict[str, float]:
    candidate_thresholds = np.unique(np.round(np.linspace(0.01, 0.99, 99), 3))
    all_results = []

    for t in candidate_thresholds:
        m = evaluate_threshold(y_true, y_prob, threshold=t)
        m["business_cost"] = (cost_fn * m["fn"]) + (cost_fp * m["fp"])
        all_results.append(m)

    valid = [r for r in all_results if r["recall"] >= min_recall]
    pool = valid if valid else all_results
    best = sorted(pool, key=lambda x: (x["business_cost"], -x["f1"], -x["recall"]))[0]
    return best


def extract_feature_importance(model_pipeline: Pipeline, top_n: int = 20) -> pd.DataFrame:
    preprocessor = model_pipeline.named_steps["preprocessor"]
    model = model_pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        out = pd.DataFrame({"feature": feature_names, "importance": importances})
    elif hasattr(model, "coef_"):
        coefs = np.abs(model.coef_[0])
        out = pd.DataFrame({"feature": feature_names, "importance": coefs})
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    return out.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


def train_and_evaluate(
    df: pd.DataFrame,
    target_col: str,
    random_state: int,
    test_size: float,
    val_size: float,
    min_recall: float,
    cost_fn: float,
    cost_fp: float,
) -> Tuple[ModelResult, pd.DataFrame]:
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=val_size,
        stratify=y_train_full,
        random_state=random_state,
    )

    numeric_cols, categorical_cols = get_feature_columns(df, target_col)
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    models = build_models(preprocessor, random_state)

    all_results: List[ModelResult] = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        val_prob = model.predict_proba(X_val)[:, 1]
        best = optimize_threshold(y_val, val_prob, min_recall, cost_fn, cost_fp)
        test_prob = model.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_threshold(y_test, test_prob, best["threshold"])
        test_metrics["pr_auc"] = average_precision_score(y_test, test_prob)

        all_results.append(
            ModelResult(
                name=name,
                model=model,
                threshold=float(best["threshold"]),
                val_metrics=best,
                test_metrics=test_metrics,
            )
        )

    best_model = sorted(
        all_results,
        key=lambda x: (
            x.val_metrics["business_cost"],
            -x.val_metrics["recall"],
            -x.val_metrics["f1"],
        ),
    )[0]

    best_test_prob = best_model.model.predict_proba(X_test)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_test, best_test_prob)
    pr_df = pd.DataFrame(
        {
            "precision": precision[:-1],
            "recall": recall[:-1],
            "threshold": thresholds,
        }
    )
    return best_model, pr_df


def print_model_report(best_model: ModelResult, feature_importance: pd.DataFrame) -> None:
    print("\n=== FINAL MODEL SELECTION ===")
    print(f"Selected model: {best_model.name}")
    print(f"Chosen threshold: {best_model.threshold:.3f}")
    print("\nValidation metrics at chosen threshold:")
    for k in ["precision", "recall", "f1", "business_cost", "fp", "fn", "tp", "tn"]:
        if k in best_model.val_metrics:
            print(f"  {k}: {best_model.val_metrics[k]:.4f}")

    print("\nTest metrics at chosen threshold:")
    for k in ["precision", "recall", "f1", "pr_auc", "fp", "fn", "tp", "tn"]:
        if k in best_model.test_metrics:
            print(f"  {k}: {best_model.test_metrics[k]:.4f}")

    if not feature_importance.empty:
        print("\nTop feature importance:")
        print(feature_importance.to_string(index=False))

    print("\n=== BUSINESS INTERPRETATION ===")
    print(
        "Threshold was chosen to minimize false negatives first (missed high-risk transactions), "
        "while controlling false positives via weighted business cost. "
        "A false negative is treated as materially more expensive than a false positive."
    )


def main() -> None:
    args = parse_args()

    df = load_dataset(args.data_path)
    inspect_dataset(df, args.target_col)

    df = clean_dataset(df, args.target_col, args.id_cols)
    df = add_derived_features(df)

    best_model, pr_df = train_and_evaluate(
        df=df,
        target_col=args.target_col,
        random_state=args.random_state,
        test_size=args.test_size,
        val_size=args.val_size,
        min_recall=args.min_recall,
        cost_fn=args.cost_fn,
        cost_fp=args.cost_fp,
    )

    feature_importance = extract_feature_importance(best_model.model, top_n=20)
    print_model_report(best_model, feature_importance)

    pr_df.to_csv(args.pr_curve_path, index=False)
    print(f"\nSaved precision-recall curve data to: {args.pr_curve_path}")


if __name__ == "__main__":
    main()
