import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, top_k_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


RAW_DATA = Path("data/nsw-australia-property-data/nsw_property_data.csv")
SIM_DATA = Path("data/vendor_simulated_projects.csv")
ARTIFACT_DIR = Path("artifacts")
MODELS_DIR = ARTIFACT_DIR / "models"
METRICS_FILE = ARTIFACT_DIR / "metrics.json"
KPI_FILE = ARTIFACT_DIR / "vendor_kpis.csv"

VENDORS = np.array(["Vendor A", "Vendor B", "Vendor C", "Vendor D", "Vendor E", "Vendor F", "Vendor G", "Vendor H"])
VENDOR_COST_BIAS = {
    "Vendor A": -0.020,
    "Vendor B": -0.010,
    "Vendor C": 0.000,
    "Vendor D": 0.010,
    "Vendor E": -0.030,
    "Vendor F": 0.020,
    "Vendor G": 0.005,
    "Vendor H": -0.015,
}
VENDOR_TIME_BIAS = {
    "Vendor A": -2,
    "Vendor B": -1,
    "Vendor C": 0,
    "Vendor D": 2,
    "Vendor E": -3,
    "Vendor F": 3,
    "Vendor G": 1,
    "Vendor H": -2,
}


def _vendor_probabilities(project_type: str, project_location: str) -> np.ndarray:
    # Deterministic location/type-dependent preference to keep recommendation learnable.
    key = f"{project_type}|{project_location}"
    h = abs(hash(key)) % 8
    base = np.array([0.12, 0.13, 0.12, 0.12, 0.13, 0.13, 0.13, 0.12], dtype=float)
    base[h] += 0.06
    base[(h + 3) % 8] += 0.03
    base = np.clip(base, 0.03, None)
    return base / base.sum()


def simulate_vendor_data(max_rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    usecols = ["council_name", "post_code", "property_type", "purchase_price", "contract_date"]
    df = pd.read_csv(RAW_DATA, usecols=usecols, nrows=max_rows, low_memory=False)

    df["purchase_price"] = pd.to_numeric(df["purchase_price"], errors="coerce")
    df["contract_date"] = pd.to_datetime(df["contract_date"], errors="coerce")
    df = df.dropna(subset=["purchase_price", "contract_date", "property_type", "post_code"]).copy()
    df = df[(df["purchase_price"] > 50_000) & (df["purchase_price"] < 20_000_000)]

    df["project_date"] = df["contract_date"]
    df["project_location"] = df["council_name"].fillna("UNKNOWN").astype(str).str.strip() + " | " + df["post_code"].astype(int).astype(str)
    df["project_type"] = df["property_type"].astype(str).str.strip().str.title()
    df["estimated_cost"] = df["purchase_price"].round(2)
    df["project_month"] = df["project_date"].dt.month
    df["project_year"] = df["project_date"].dt.year

    # Assign vendor based on deterministic location/type probabilities.
    probs = np.vstack([_vendor_probabilities(pt, loc) for pt, loc in zip(df["project_type"], df["project_location"])])
    draws = [rng.choice(VENDORS, p=p) for p in probs]
    df["vendor_name"] = draws

    # Baseline timelines by project type.
    pt = df["project_type"].str.lower()
    baseline_days = np.where(
        pt.str.contains("commercial|retail|office|industrial|shop", na=False),
        60,
        np.where(pt.str.contains("unit|apartment|flat|townhouse|villa", na=False), 40, 30),
    )
    df["estimated_timeline_days"] = baseline_days.astype(int)

    cost_noise = rng.uniform(-0.08, 0.12, len(df))
    vendor_cost_bias = df["vendor_name"].map(VENDOR_COST_BIAS).fillna(0).to_numpy()
    seasonal_cost_bias = np.where(df["project_month"].isin([11, 12]), 0.01, 0.0)
    final_cost_mult = 1.0 + cost_noise + vendor_cost_bias + seasonal_cost_bias
    final_cost_mult = np.clip(final_cost_mult, 0.80, 1.30)
    df["actual_cost"] = (df["estimated_cost"] * final_cost_mult).round(2)

    delay_noise = rng.integers(-4, 12, len(df))
    vendor_time_bias = df["vendor_name"].map(VENDOR_TIME_BIAS).fillna(0).to_numpy()
    seasonal_delay = np.where(df["project_month"].isin([11, 12, 1]), 2, 0)
    final_delay = delay_noise + vendor_time_bias + seasonal_delay
    df["actual_timeline_days"] = (df["estimated_timeline_days"] + final_delay).clip(lower=5)

    df["cost_variance_pct"] = ((df["actual_cost"] - df["estimated_cost"]) / df["estimated_cost"] * 100.0).round(2)
    df["delay_days"] = (df["actual_timeline_days"] - df["estimated_timeline_days"]).astype(int)
    df["on_time_flag"] = (df["delay_days"] <= 0).astype(int)

    return df[
        [
            "project_date",
            "project_year",
            "project_month",
            "project_location",
            "project_type",
            "vendor_name",
            "estimated_cost",
            "actual_cost",
            "cost_variance_pct",
            "estimated_timeline_days",
            "actual_timeline_days",
            "delay_days",
            "on_time_flag",
        ]
    ].sort_values("project_date")


def compute_vendor_kpis(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("vendor_name", as_index=False).agg(
        projects_completed=("vendor_name", "count"),
        avg_estimated_cost=("estimated_cost", "mean"),
        avg_actual_cost=("actual_cost", "mean"),
        avg_cost_variance_pct=("cost_variance_pct", "mean"),
        avg_delay_days=("delay_days", "mean"),
        on_time_pct=("on_time_flag", "mean"),
    )
    g["on_time_pct"] = g["on_time_pct"] * 100.0
    g["cost_score"] = (100 - (g["avg_cost_variance_pct"].abs() * 5)).clip(lower=0, upper=100)
    g["time_score"] = (100 - (g["avg_delay_days"].clip(lower=0) * 8)).clip(lower=0, upper=100)
    exp_scaled = (g["projects_completed"] - g["projects_completed"].min()) / (
        (g["projects_completed"].max() - g["projects_completed"].min()) + 1e-9
    )
    g["experience_score"] = (20 + exp_scaled * 80).clip(lower=20, upper=100)
    g["vendor_score"] = (
        0.4 * g["cost_score"] + 0.4 * g["time_score"] + 0.2 * g["experience_score"]
    ).round(2)
    return g.sort_values("vendor_score", ascending=False)


def build_preprocessor(cat_cols: list[str], num_cols: list[str], *, ohe_min_frequency: int) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=ohe_min_frequency)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )


def train_models(df: pd.DataFrame, *, compact: bool) -> dict:
    cutoff = df["project_date"].quantile(0.80)
    train_df = df[df["project_date"] <= cutoff].copy()
    test_df = df[df["project_date"] > cutoff].copy()

    feature_cols = ["project_location", "project_type", "project_month", "estimated_cost"]
    num_cols = ["project_month", "estimated_cost"]
    cat_cols = ["project_location", "project_type"]
    ohe_min_frequency = 12 if compact else 50

    X_train = train_df[feature_cols]
    X_test = test_df[feature_cols]

    if compact:
        cost_rf = dict(n_estimators=80, max_depth=16, min_samples_leaf=10, random_state=42, n_jobs=-1)
        time_rf = dict(n_estimators=80, max_depth=14, min_samples_leaf=12, random_state=42, n_jobs=-1)
        vendor_rf = dict(
            n_estimators=80,
            max_depth=14,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )
    else:
        cost_rf = dict(n_estimators=240, max_depth=22, min_samples_leaf=6, random_state=42, n_jobs=-1)
        time_rf = dict(n_estimators=220, max_depth=20, min_samples_leaf=8, random_state=42, n_jobs=-1)
        vendor_rf = dict(
            n_estimators=260,
            max_depth=20,
            min_samples_leaf=6,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )

    # Cost model
    cost_model = Pipeline(
        steps=[
            ("prep", build_preprocessor(cat_cols, num_cols, ohe_min_frequency=ohe_min_frequency)),
            (
                "reg",
                RandomForestRegressor(**cost_rf),
            ),
        ]
    )
    cost_model.fit(X_train, train_df["actual_cost"])
    cost_pred = cost_model.predict(X_test)

    # Timeline model
    time_model = Pipeline(
        steps=[
            ("prep", build_preprocessor(cat_cols, num_cols, ohe_min_frequency=ohe_min_frequency)),
            (
                "reg",
                RandomForestRegressor(**time_rf),
            ),
        ]
    )
    time_model.fit(X_train, train_df["actual_timeline_days"])
    time_pred = time_model.predict(X_test)

    # Vendor recommendation model
    vendor_model = Pipeline(
        steps=[
            ("prep", build_preprocessor(cat_cols, num_cols, ohe_min_frequency=ohe_min_frequency)),
            (
                "clf",
                RandomForestClassifier(**vendor_rf),
            ),
        ]
    )
    vendor_model.fit(X_train, train_df["vendor_name"])
    vendor_proba = vendor_model.predict_proba(X_test)
    vendor_pred = vendor_model.predict(X_test)
    classes = vendor_model.named_steps["clf"].classes_
    y_true_idx = pd.Series(test_df["vendor_name"]).map({c: i for i, c in enumerate(classes)}).to_numpy()

    metrics = {
        "rows_total": int(len(df)),
        "rows_train": int(len(train_df)),
        "rows_test": int(len(test_df)),
        "split_cutoff": str(pd.Timestamp(cutoff).date()),
        "cost_model": {
            "MAE": float(mean_absolute_error(test_df["actual_cost"], cost_pred)),
            "R2": float(r2_score(test_df["actual_cost"], cost_pred)),
            "MAPE_percent": float(
                np.mean(np.abs((test_df["actual_cost"] - cost_pred) / np.maximum(test_df["actual_cost"], 1))) * 100.0
            ),
        },
        "timeline_model": {
            "MAE_days": float(mean_absolute_error(test_df["actual_timeline_days"], time_pred)),
            "R2": float(r2_score(test_df["actual_timeline_days"], time_pred)),
        },
        "vendor_model": {
            "top1_accuracy": float((vendor_pred == test_df["vendor_name"]).mean()),
            "top3_accuracy": float(top_k_accuracy_score(y_true_idx, vendor_proba, k=3, labels=np.arange(len(classes)))),
        },
    }
    return {"cost_model": cost_model, "time_model": time_model, "vendor_model": vendor_model, "metrics": metrics}


def main(max_rows: int, seed: int, *, compact: bool) -> None:
    if not RAW_DATA.exists():
        raise FileNotFoundError(f"Missing raw dataset: {RAW_DATA}")

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    sim_df = simulate_vendor_data(max_rows=max_rows, seed=seed)
    output_sim_path = SIM_DATA
    try:
        sim_df.to_csv(output_sim_path, index=False)
    except PermissionError:
        output_sim_path = SIM_DATA.with_name(f"{SIM_DATA.stem}_{seed}_{max_rows}.csv")
        sim_df.to_csv(output_sim_path, index=False)

    kpi_df = compute_vendor_kpis(sim_df)
    kpi_df.to_csv(KPI_FILE, index=False)

    trained = train_models(sim_df, compact=compact)
    joblib.dump(trained["cost_model"], MODELS_DIR / "cost_model.joblib")
    joblib.dump(trained["time_model"], MODELS_DIR / "timeline_model.joblib")
    joblib.dump(trained["vendor_model"], MODELS_DIR / "vendor_model.joblib")

    with METRICS_FILE.open("w", encoding="utf-8") as f:
        json.dump(trained["metrics"], f, indent=2)

    print(f"Simulated dataset: {output_sim_path} ({len(sim_df):,} rows)")
    print(f"Vendor KPIs: {KPI_FILE}")
    print(f"Model metrics: {METRICS_FILE}")
    print("Saved models to artifacts/models/")
    print(json.dumps(trained["metrics"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build deterministic vendor simulation, KPIs, and ML artifacts.")
    parser.add_argument("--max-rows", type=int, default=400_000, help="Read first N rows from raw data.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic simulation.")
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Smaller sklearn models for tighter joblib sizes (e.g. Streamlit Cloud).",
    )
    args = parser.parse_args()
    main(max_rows=args.max_rows, seed=args.seed, compact=args.compact)
