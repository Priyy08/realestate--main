# Real estate vendor intelligence demo

This project builds a **simulated vendor quotation + execution** dataset from NSW property sales, trains models offline, and serves a **Streamlit dashboard**.

## Setup

1. Place the Kaggle dataset under `data/nsw-australia-property-data/` (or adjust paths in `build_vendor_pipeline.py`).
2. Install Python deps:

```bash
python -m pip install pandas numpy scikit-learn joblib streamlit altair
```

3. Generate artifacts:

```bash
python build_vendor_pipeline.py --max-rows 120000 --seed 42
```

4. Run the dashboard:

```bash
python -m streamlit run vendor_dashboard.py --server.port 8052
```

## Notes

- `data/` and `artifacts/` are intentionally **gitignored** because they can be very large.
- The dashboard is transparent that vendor performance is **simulated** for demonstration.
