import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_FILE = Path("data/nsw-australia-property-data/nsw_property_data.csv")


def load_data(path: Path, max_rows: int | None) -> pd.DataFrame:
    cols = [
        "property_id",
        "purchase_price",
        "address",
        "post_code",
        "property_type",
        "area",
        "area_type",
        "contract_date",
        "settlement_date",
        "council_name",
        "zoning",
        "nature_of_property",
        "primary_purpose",
        "legal_description",
    ]
    df = pd.read_csv(path, usecols=cols, nrows=max_rows, low_memory=False)
    return df


def clean_and_feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["purchase_price"] = pd.to_numeric(df["purchase_price"], errors="coerce")
    df["area"] = pd.to_numeric(df["area"], errors="coerce")
    df["contract_date"] = pd.to_datetime(df["contract_date"], errors="coerce")
    df["settlement_date"] = pd.to_datetime(df["settlement_date"], errors="coerce")
    df = df.dropna(subset=["purchase_price", "contract_date"])
    df = df[df["purchase_price"] > 0]

    # Build a transaction key to compare repeated sales of same property/lot.
    df["transaction_key"] = df["legal_description"].fillna(
        df["address"].fillna("") + "|" + df["post_code"].astype(str)
    )
    df["days_to_settlement"] = (df["settlement_date"] - df["contract_date"]).dt.days
    df["contract_year"] = df["contract_date"].dt.year
    df["contract_month"] = df["contract_date"].dt.month
    df["contract_quarter"] = df["contract_date"].dt.quarter

    # Label for "quotation increase": current sale price > previous sale price of same key.
    df = df.sort_values(["transaction_key", "contract_date"])
    df["previous_price_same_property"] = df.groupby("transaction_key")["purchase_price"].shift(1)
    df["price_increase_flag"] = (
        df["purchase_price"] > df["previous_price_same_property"]
    ).astype(int)

    return df


def temporal_split(df: pd.DataFrame, date_col: str = "contract_date", quantile: float = 0.8):
    cutoff = df[date_col].quantile(quantile)
    train = df[df[date_col] <= cutoff].copy()
    test = df[df[date_col] > cutoff].copy()
    return train, test, cutoff


def build_preprocessor(categorical_cols: list[str], numeric_cols: list[str]) -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )
    return preprocessor


def train_price_model(train_df: pd.DataFrame, test_df: pd.DataFrame):
    features = [
        "post_code",
        "property_type",
        "area",
        "area_type",
        "council_name",
        "zoning",
        "nature_of_property",
        "primary_purpose",
        "contract_year",
        "contract_month",
        "contract_quarter",
        "days_to_settlement",
    ]
    numeric_cols = ["area", "contract_year", "contract_month", "contract_quarter", "days_to_settlement"]
    categorical_cols = [c for c in features if c not in numeric_cols]

    X_train = train_df[features]
    y_train = train_df["purchase_price"]
    X_test = test_df[features]
    y_test = test_df["purchase_price"]

    pipeline = Pipeline(
        steps=[
            ("prep", build_preprocessor(categorical_cols, numeric_cols)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=220,
                    max_depth=24,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)
    mape = np.mean(np.abs((y_test - pred) / np.maximum(y_test, 1))) * 100
    return pipeline, {"MAE": mae, "R2": r2, "MAPE_percent": mape}, features


def train_increase_classifier(train_df: pd.DataFrame, test_df: pd.DataFrame):
    clf_df_train = train_df.dropna(subset=["previous_price_same_property"]).copy()
    clf_df_test = test_df.dropna(subset=["previous_price_same_property"]).copy()

    features = [
        "previous_price_same_property",
        "post_code",
        "property_type",
        "area",
        "area_type",
        "council_name",
        "zoning",
        "nature_of_property",
        "primary_purpose",
        "contract_year",
        "contract_month",
        "contract_quarter",
    ]
    numeric_cols = ["previous_price_same_property", "area", "contract_year", "contract_month", "contract_quarter"]
    categorical_cols = [c for c in features if c not in numeric_cols]

    X_train = clf_df_train[features]
    y_train = clf_df_train["price_increase_flag"]
    X_test = clf_df_test[features]
    y_test = clf_df_test["price_increase_flag"]

    pipeline = Pipeline(
        steps=[
            ("prep", build_preprocessor(categorical_cols, numeric_cols)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=260,
                    max_depth=22,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "ROC_AUC": roc_auc_score(y_test, proba),
    }
    report = classification_report(y_test, pred, digits=4)
    return pipeline, metrics, report, features


def print_top_factors(pipeline: Pipeline, input_features: list[str], top_n: int = 15):
    model = pipeline.named_steps["model"]
    prep = pipeline.named_steps["prep"]
    transformed_names = prep.get_feature_names_out(input_features)
    importances = model.feature_importances_
    order = np.argsort(importances)[::-1][:top_n]

    print("\nTop factors:")
    for idx in order:
        print(f"  {transformed_names[idx]} -> {importances[idx]:.4f}")


def run(max_rows: int | None):
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    print(f"Loading data from {DATA_FILE} ...")
    raw = load_data(DATA_FILE, max_rows=max_rows)
    data = clean_and_feature_engineer(raw)
    train_df, test_df, cutoff = temporal_split(data)

    print(f"Rows after cleaning: {len(data):,}")
    print(f"Temporal split cutoff (80%): {cutoff.date()}")
    print(f"Train rows: {len(train_df):,}, Test rows: {len(test_df):,}")

    print("\nTraining price quotation model ...")
    price_model, price_metrics, price_features = train_price_model(train_df, test_df)
    print("Price model metrics:")
    for k, v in price_metrics.items():
        print(f"  {k}: {v:.4f}")
    print_top_factors(price_model, price_features, top_n=12)

    print("\nTraining quotation increase classifier ...")
    cls_model, cls_metrics, cls_report, cls_features = train_increase_classifier(train_df, test_df)
    print("Increase classifier metrics:")
    for k, v in cls_metrics.items():
        print(f"  {k}: {v:.4f}")
    print("\nClassification report:")
    print(cls_report)
    print_top_factors(cls_model, cls_features, top_n=12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train NSW property quotation prediction and increase classification models."
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=500_000,
        help="Read only first N rows for faster experimentation (default: 500000).",
    )
    args = parser.parse_args()

    run(max_rows=args.max_rows)
