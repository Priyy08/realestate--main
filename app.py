from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_FILE = Path("data/nsw-australia-property-data/nsw_property_data.csv")


@st.cache_resource(show_spinner=True)
def train_area_price_model(max_rows: int, min_year: int):
    df = pd.read_csv(
        DATA_FILE,
        usecols=["area", "purchase_price", "contract_date", "post_code", "property_type", "council_name"],
        nrows=max_rows,
        low_memory=False,
    )
    df["area"] = pd.to_numeric(df["area"], errors="coerce")
    df["purchase_price"] = pd.to_numeric(df["purchase_price"], errors="coerce")
    df["contract_date"] = pd.to_datetime(df["contract_date"], errors="coerce")
    df = df.dropna(subset=["area", "purchase_price", "contract_date", "post_code", "property_type"])
    df = df[(df["area"] > 0) & (df["purchase_price"] > 0) & (df["purchase_price"] < 20_000_000)]

    # Add time signals that help price trends.
    df["contract_year"] = df["contract_date"].dt.year
    df["contract_month"] = df["contract_date"].dt.month
    df = df[df["contract_year"] >= min_year]
    df["post_code"] = df["post_code"].astype(str)
    df["property_type"] = df["property_type"].astype(str)
    df["council_name"] = df["council_name"].astype(str)

    # Time split so testing simulates future quotations.
    cutoff = df["contract_date"].quantile(0.8)
    train_df = df[df["contract_date"] <= cutoff].copy()
    test_df = df[df["contract_date"] > cutoff].copy()

    features = ["area", "post_code", "property_type", "council_name", "contract_year", "contract_month"]
    numeric_cols = ["area", "contract_year", "contract_month"]
    categorical_cols = ["post_code", "property_type", "council_name"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=200)),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("prep", preprocessor),
            (
                "reg",
                RandomForestRegressor(
                    n_estimators=320,
                    max_depth=26,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    # Learn on log-price to reduce large-price skew and improve MAE stability.
    y_train_log = np.log1p(train_df["purchase_price"])
    model.fit(train_df[features], y_train_log)

    pred_log = model.predict(test_df[features])
    preds = np.expm1(pred_log)
    preds = np.clip(preds, 0, None)
    metrics = {
        "MAE": float(mean_absolute_error(test_df["purchase_price"], preds)),
        "R2": float(r2_score(test_df["purchase_price"], preds)),
        "rows_used": int(len(df)),
        "min_year": int(min_year),
    }
    defaults = {
        "post_code": str(train_df["post_code"].mode().iloc[0]),
        "property_type": str(train_df["property_type"].mode().iloc[0]),
        "council_name": str(train_df["council_name"].mode().iloc[0]),
        "contract_year": int(train_df["contract_year"].max()),
        "contract_month": 6,
    }
    options = {
        "post_codes": sorted(train_df["post_code"].value_counts().head(300).index.tolist()),
        "property_types": sorted(train_df["property_type"].dropna().unique().tolist()),
        "councils": sorted(train_df["council_name"].value_counts().head(120).index.tolist()),
    }
    return model, metrics, defaults, options


st.set_page_config(page_title="Area to Price Predictor", layout="centered")
st.title("Machine Learning Price Prediction")
st.caption("Enter area and get predicted quotation price.")

if not DATA_FILE.exists():
    st.error(f"Dataset not found: {DATA_FILE}")
    st.stop()

with st.sidebar:
    st.header("Model Setup")
    max_rows = st.number_input(
        "Rows to train on",
        min_value=100_000,
        max_value=4_854_814,
        value=500_000,
        step=100_000,
    )
    min_year = st.number_input("Train from year", min_value=1990, max_value=2025, value=2015, step=1)

model, metrics, defaults, options = train_area_price_model(int(max_rows), int(min_year))

c1, c2, c3 = st.columns(3)
c1.metric("Rows Used", f"{metrics['rows_used']:,}")
c2.metric("MAE", f"{metrics['MAE']:.0f}")
c3.metric("R2", f"{metrics['R2']:.4f}")
st.caption(f"Model trained on sales from {metrics['min_year']} onwards.")

st.subheader("Predict Price From Area")
st.caption("Area is required. Optional context helps improve accuracy.")
area_input = st.number_input("Area", min_value=1.0, value=600.0, step=10.0)

with st.expander("Optional fields (recommended for better accuracy)", expanded=True):
    x1, x2 = st.columns(2)
    with x1:
        post_code = st.selectbox(
            "Post code",
            options["post_codes"],
            index=options["post_codes"].index(defaults["post_code"])
            if defaults["post_code"] in options["post_codes"]
            else 0,
        )
        property_type = st.selectbox(
            "Property type",
            options["property_types"],
            index=options["property_types"].index(defaults["property_type"])
            if defaults["property_type"] in options["property_types"]
            else 0,
        )
    with x2:
        council_name = st.selectbox(
            "Council",
            options["councils"],
            index=options["councils"].index(defaults["council_name"])
            if defaults["council_name"] in options["councils"]
            else 0,
        )
        contract_year = st.number_input(
            "Contract year",
            min_value=1990,
            max_value=2035,
            value=defaults["contract_year"],
            step=1,
        )
        contract_month = st.number_input("Contract month", min_value=1, max_value=12, value=defaults["contract_month"])

if st.button("Predict Price", type="primary"):
    input_df = pd.DataFrame(
        [
            {
                "area": area_input,
                "post_code": str(post_code),
                "property_type": str(property_type),
                "council_name": str(council_name),
                "contract_year": int(contract_year),
                "contract_month": int(contract_month),
            }
        ]
    )
    predicted_price = np.expm1(model.predict(input_df))[0]
    st.success(f"Predicted quotation: ${predicted_price:,.0f}")
