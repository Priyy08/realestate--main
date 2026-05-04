import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt


SIM_DATA = Path("data/vendor_simulated_projects.csv")
KPI_FILE = Path("artifacts/vendor_kpis.csv")
METRICS_FILE = Path("artifacts/metrics.json")
MODELS_DIR = Path("artifacts/models")


@st.cache_data(show_spinner=False)
def load_data():
    sim_path = SIM_DATA
    if not sim_path.exists():
        candidates = sorted(Path("data").glob("vendor_simulated_projects*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not candidates:
            raise FileNotFoundError("No simulated vendor CSV found in data/")
        sim_path = candidates[0]
    df = pd.read_csv(sim_path, parse_dates=["project_date"])
    kpi = pd.read_csv(KPI_FILE)
    with METRICS_FILE.open("r", encoding="utf-8") as f:
        metrics = json.load(f)
    return df, kpi, metrics


@st.cache_resource(show_spinner=False)
def load_models():
    cost_model = joblib.load(MODELS_DIR / "cost_model.joblib")
    timeline_model = joblib.load(MODELS_DIR / "timeline_model.joblib")
    vendor_model = joblib.load(MODELS_DIR / "vendor_model.joblib")
    return cost_model, timeline_model, vendor_model


def require_artifacts():
    needed = [
        KPI_FILE,
        METRICS_FILE,
        MODELS_DIR / "cost_model.joblib",
        MODELS_DIR / "timeline_model.joblib",
        MODELS_DIR / "vendor_model.joblib",
    ]
    missing = [p for p in needed if not p.exists()]
    if missing:
        st.error("Missing pipeline artifacts. Run: `python build_vendor_pipeline.py`")
        st.code("\n".join(str(p) for p in missing))
        st.stop()
    sim_candidates = [SIM_DATA] if SIM_DATA.exists() else sorted(Path("data").glob("vendor_simulated_projects*.csv"))
    if not sim_candidates:
        st.error("Missing simulated CSV in data/. Run: `python build_vendor_pipeline.py`")
        st.stop()


@st.cache_data(show_spinner=False)
def sample_for_scatter(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    if len(df) <= n:
        return df
    return df.sample(n=n, random_state=seed)


def compute_vendor_kpis_from_projects(projects_df: pd.DataFrame) -> pd.DataFrame:
    g = projects_df.groupby("vendor_name", as_index=False).agg(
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
    g["vendor_score"] = (0.4 * g["cost_score"] + 0.4 * g["time_score"] + 0.2 * g["experience_score"]).round(2)
    return g.sort_values("vendor_score", ascending=False)


def metric_card(title: str, value_html: str, subtitle_html: str, icon_svg: str) -> str:
    return f"""
    <div class="metric-card">
      <div class="metric-icon" aria-hidden="true">{icon_svg}</div>
      <div class="metric-title">{title}</div>
      <div class="metric-value">{value_html}</div>
      <div class="metric-sub">{subtitle_html}</div>
    </div>
    """


ICONS = {
    "users": """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
      <path d="M16 11a4 4 0 1 0-8 0 4 4 0 0 0 8 0Z" stroke="#3b82f6" stroke-width="2"/>
      <path d="M3 20a7 7 0 0 1 14 0" stroke="#3b82f6" stroke-width="2" stroke-linecap="round"/>
    </svg>""",
    "grid": """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
      <path d="M7 7h4v4H7V7Zm6 0h4v4h-4V7Zm-6 6h4v4H7v-4Zm6 0h4v4h-4v-4Z" stroke="#22c55e" stroke-width="2"/>
    </svg>""",
    "clock": """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
      <path d="M12 22a10 10 0 1 0-10-10 10 10 0 0 0 10 10Z" stroke="#f59e0b" stroke-width="2"/>
      <path d="M12 7v6l3 2" stroke="#f59e0b" stroke-width="2" stroke-linecap="round"/>
    </svg>""",
    "trend": """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
      <path d="M4 16l6-6 4 4 6-8" stroke="#ef4444" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M16 6h4v4" stroke="#ef4444" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>""",
    "calendar": """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
      <path d="M7 3v3M17 3v3M4 9h16" stroke="#64748b" stroke-width="2" stroke-linecap="round"/>
      <path d="M6 5h12a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2Z" stroke="#64748b" stroke-width="2"/>
    </svg>""",
}


def inject_theme_css(dark: bool) -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

        html, body, [class*="css"]  {{
          font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif;
        }}

        :root {{
          --app-bg: {"#0b1220" if dark else "#f6f7fb"};
          --panel: {"#0f172a" if dark else "#ffffff"};
          --sidebar-bg: {"#0b1220" if dark else "#f3f4f6"};
          --text: {"#e5e7eb" if dark else "#111827"};
          --muted: {"#94a3b8" if dark else "#6b7280"};
          --border: {"#1f2a44" if dark else "#e5e7eb"};
          --shadow: {"0 10px 30px rgba(0, 0, 0, 0.35)" if dark else "0 10px 30px rgba(17, 24, 39, 0.06)"};
        }}

        .stApp {{
          background: var(--app-bg);
          color: var(--text);
        }}

        [data-testid="stSidebar"] {{
          background: var(--sidebar-bg);
          border-right: 1px solid var(--border);
        }}

        [data-testid="stSidebar"] .block-container {{
          padding-top: 1.1rem;
        }}

        .block-container {{
          padding-top: 1.1rem;
          padding-bottom: 1.25rem;
          max-width: 1200px;
        }}

        .rf-brand {{
          display:flex;
          align-items:center;
          gap: 10px;
          margin: 6px 0 14px 0;
        }}
        .rf-logo {{
          width: 34px; height: 34px; border-radius: 10px;
          background: linear-gradient(135deg, #2563eb, #60a5fa);
          box-shadow: 0 10px 22px rgba(37, 99, 235, 0.25);
        }}
        .rf-title {{ font-weight: 700; font-size: 0.95rem; line-height: 1.1; color: var(--text); }}
        .rf-sub {{ font-size: 0.78rem; color: var(--muted); margin-top: 2px; }}

        .nav-label {{
          font-size: 0.72rem;
          letter-spacing: 0.08em;
          text-transform: uppercase;
          color: var(--muted);
          margin: 14px 0 8px 2px;
        }}

        .metric-card {{
          position: relative;
          background: var(--panel);
          border: 1px solid var(--border);
          border-radius: 14px;
          padding: 14px 14px 12px 14px;
          box-shadow: var(--shadow);
          min-height: 92px;
        }}
        .metric-title {{
          color: var(--muted);
          font-size: 0.82rem;
          margin-bottom: 6px;
        }}
        .metric-value {{
          font-size: 1.35rem;
          font-weight: 700;
          color: var(--text);
          line-height: 1.1;
        }}
        .metric-sub {{
          margin-top: 6px;
          color: var(--muted);
          font-size: 0.82rem;
        }}
        .metric-icon {{
          position:absolute;
          top: 12px;
          right: 12px;
          width: 34px;
          height: 34px;
          border-radius: 12px;
          background: rgba(148, 163, 184, 0.12);
          display:flex;
          align-items:center;
          justify-content:center;
        }}

        .page-title {{
          font-size: 1.75rem;
          font-weight: 800;
          letter-spacing: -0.02em;
          margin: 0;
          color: var(--text);
        }}
        .page-sub {{
          margin-top: 6px;
          color: var(--muted);
          font-size: 0.95rem;
        }}

        .chart-card {{
          background: var(--panel);
          border: 1px solid var(--border);
          border-radius: 16px;
          padding: 14px 14px 8px 14px;
          box-shadow: var(--shadow);
        }}
        .chart-title {{
          display:flex;
          align-items:center;
          gap: 8px;
          font-weight: 700;
          color: var(--text);
          margin: 2px 0 10px 2px;
        }}

        .user-pill {{
          margin-top: 18px;
          padding: 12px;
          border: 1px solid var(--border);
          border-radius: 14px;
          background: rgba(148, 163, 184, 0.10);
        }}

        /* Streamlit chrome */
        header[data-testid="stHeader"] {{
          background: transparent;
        }}
        [data-testid="stToolbar"] {{
          background: transparent;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(page_title="RentFlow Vendor", layout="wide")

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"
if "dark" not in st.session_state:
    st.session_state.dark = False
if "filter_rev" not in st.session_state:
    st.session_state.filter_rev = 0

inject_theme_css(bool(st.session_state.dark))

require_artifacts()
df, _kpi_snapshot, metrics = load_data()
cost_model, timeline_model, vendor_model = load_models()

min_date = df["project_date"].min().date()
max_date = df["project_date"].max().date()
all_vendors = sorted(df["vendor_name"].dropna().unique().tolist())
all_types = sorted(df["project_type"].dropna().unique().tolist())

with st.sidebar:
    st.markdown(
        """
        <div class="rf-brand">
          <div class="rf-logo"></div>
          <div>
            <div class="rf-title">RentFlow Vendor</div>
            <div class="rf-sub">Quotation Intelligence</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="nav-label">Main menu</div>', unsafe_allow_html=True)
    for label in ["Dashboard", "Vendors", "Forecast"]:
        active = st.session_state.page == label
        if st.sidebar.button(label, use_container_width=True, type="primary" if active else "secondary"):
            st.session_state.page = label

    st.divider()
    with st.expander("Filters (Power BI style)", expanded=True):
        rev = int(st.session_state.filter_rev)
        date_range = st.date_input(
            "Project date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key=f"flt_date_{rev}",
        )
        sel_vendors = st.multiselect("Vendors", options=all_vendors, default=[], key=f"flt_vendors_{rev}")
        sel_types = st.multiselect("Project types", options=all_types, default=[], key=f"flt_types_{rev}")
        if st.button("Reset filters", use_container_width=True, key=f"flt_reset_{rev}"):
            st.session_state.filter_rev = rev + 1
            st.rerun()

    st.divider()
    st.caption("Offline pipeline")
    st.caption("Run `python build_vendor_pipeline.py`")

    st.markdown(
        """
        <div class="user-pill">
          <div style="display:flex; align-items:center; gap:10px;">
            <div style="width:34px;height:34px;border-radius:999px;background:#111827;color:#fff;display:flex;align-items:center;justify-content:center;font-weight:800;">A</div>
            <div>
              <div style="font-weight:700;font-size:0.9rem;color:var(--text);">Admin User</div>
              <div style="font-size:0.78rem;color:var(--muted);">RentFlow Properties</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

df_filt = df.copy()
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = date_range
    df_filt = df_filt[(df_filt["project_date"].dt.date >= start_d) & (df_filt["project_date"].dt.date <= end_d)]
if sel_vendors:
    df_filt = df_filt[df_filt["vendor_name"].isin(sel_vendors)]
if sel_types and len(sel_types) < len(all_types):
    df_filt = df_filt[df_filt["project_type"].isin(sel_types)]

if len(df_filt) == 0:
    kpi_view = pd.DataFrame(
        columns=[
            "vendor_name",
            "projects_completed",
            "avg_estimated_cost",
            "avg_actual_cost",
            "avg_cost_variance_pct",
            "avg_delay_days",
            "on_time_pct",
            "cost_score",
            "time_score",
            "experience_score",
            "vendor_score",
        ]
    )
else:
    kpi_view = compute_vendor_kpis_from_projects(df_filt)

menu = st.session_state.page

h1, h2 = st.columns([0.78, 0.22], gap="large")
with h1:
    st.markdown(f'<div class="page-title">{menu}</div>', unsafe_allow_html=True)
    if menu == "Dashboard":
        st.markdown(
            '<div class="page-sub">Overview of vendor quotations, execution, and model performance.</div>',
            unsafe_allow_html=True,
        )
    elif menu == "Vendors":
        st.markdown('<div class="page-sub">Vendor leaderboard and score breakdown.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="page-sub">Forecast actual cost, timeline, and vendor recommendations.</div>', unsafe_allow_html=True)

with h2:
    dark = st.toggle("Dark mode", value=bool(st.session_state.dark))
    if dark != bool(st.session_state.dark):
        st.session_state.dark = dark
        st.rerun()

st.info("Vendor execution is simulated from public property transactions for demonstration purposes.")

if len(df_filt) == 0:
    st.warning("No rows match the current filters. Adjust the sidebar filters to see analytics visuals.")

if menu == "Dashboard" and len(df_filt) > 0:
    highest_cost_overrun = df_filt.loc[df_filt["cost_variance_pct"].idxmax()]
    highest_delay = df_filt.loc[df_filt["delay_days"].idxmax()]
    best_vendor = kpi_view.sort_values("vendor_score", ascending=False).iloc[0]

    a, b, c, d, e, f = st.columns(6)
    a.markdown(metric_card("Projects", f"{len(df_filt):,}", "&nbsp;", ICONS["users"]), unsafe_allow_html=True)
    b.markdown(metric_card("Active vendors", f"{df_filt['vendor_name'].nunique()}", "&nbsp;", ICONS["grid"]), unsafe_allow_html=True)
    c.markdown(
        metric_card(
            "Avg cost variance",
            f"{df_filt['cost_variance_pct'].mean():.2f}%",
            "Across filtered projects",
            ICONS["clock"],
        ),
        unsafe_allow_html=True,
    )
    d.markdown(metric_card("Avg delay", f"{df_filt['delay_days'].mean():.2f} days", "Execution slippage", ICONS["clock"]), unsafe_allow_html=True)
    e.markdown(
        metric_card(
            "Highest overrun",
            f"{highest_cost_overrun['cost_variance_pct']:.2f}%",
            f"{highest_cost_overrun['vendor_name']}",
            ICONS["trend"],
        ),
        unsafe_allow_html=True,
    )
    f.markdown(
        metric_card(
            "Top vendor",
            f"{best_vendor['vendor_name']}",
            f"Score {best_vendor['vendor_score']:.2f}",
            ICONS["calendar"],
        ),
        unsafe_allow_html=True,
    )

    monthly = (
        df_filt.assign(month=df_filt["project_date"].dt.to_period("M").astype(str))
        .groupby("month", as_index=False)
        .agg(
            estimated_cost=("estimated_cost", "sum"),
            actual_cost=("actual_cost", "sum"),
            avg_delay_days=("delay_days", "mean"),
        )
    )
    left, right = st.columns(2)
    with left:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Monthly cost</div>', unsafe_allow_html=True)
        long = monthly.melt(id_vars=["month"], value_vars=["estimated_cost", "actual_cost"], var_name="series", value_name="amount")
        long["series"] = long["series"].map({"estimated_cost": "Estimated", "actual_cost": "Actual"})
        cost_bars = (
            alt.Chart(long)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                x=alt.X("month:N", title="Month"),
                y=alt.Y("amount:Q", title="Amount"),
                color=alt.Color(
                    "series:N",
                    scale=alt.Scale(domain=["Estimated", "Actual"], range=["#22c55e", "#f59e0b"]),
                    legend=alt.Legend(title=None),
                ),
                xOffset=alt.XOffset("series:N"),
                tooltip=["month", "series", alt.Tooltip("amount:Q", format=",.0f")],
            )
            .properties(height=320)
            .configure_view(strokeWidth=0)
            .configure_axis(grid=False)
        )
        st.altair_chart(cost_bars, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Delay trend</div>', unsafe_allow_html=True)
        delay_line = (
            alt.Chart(monthly)
            .mark_line(color="#ec4899", strokeWidth=3, point=alt.OverlayMarkDef(filled=True, size=70, color="#ec4899"))
            .encode(
                x=alt.X("month:N", title="Month"),
                y=alt.Y("avg_delay_days:Q", title="Avg delay (days)"),
                tooltip=["month", alt.Tooltip("avg_delay_days:Q", format=".2f")],
            )
            .properties(height=320)
            .configure_view(strokeWidth=0)
            .configure_axis(grid=False)
        )
        st.altair_chart(delay_line, use_container_width=True)
        st.caption(f"Max delay event: {highest_delay['vendor_name']} ({highest_delay['delay_days']} days)")
        st.markdown("</div>", unsafe_allow_html=True)

    st.divider()
    st.subheader("Visual Analytics")
    st.caption("Interactive charts driven by the same simulated project data.")

    vendor_filter = st.multiselect(
        "Refine vendors (optional)",
        options=sorted(df_filt["vendor_name"].dropna().unique().tolist()),
        default=[],
    )
    df_v = df_filt if not vendor_filter else df_filt[df_filt["vendor_name"].isin(vendor_filter)]

    g1, g2 = st.columns(2)
    with g1:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Vendor score</div>', unsafe_allow_html=True)
        score_chart = (
            alt.Chart(kpi_view.sort_values("vendor_score", ascending=False))
            .mark_bar(cornerRadiusEnd=4, color="#3b82f6")
            .encode(
                x=alt.X("vendor_name:N", sort="-y", title="Vendor"),
                y=alt.Y("vendor_score:Q", title="Vendor score"),
                tooltip=["vendor_name", "vendor_score", "projects_completed", "avg_cost_variance_pct", "avg_delay_days"],
            )
            .properties(height=320)
            .interactive()
        )
        st.altair_chart(score_chart, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with g2:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Vendor portfolio + delivery quality</div>', unsafe_allow_html=True)
        mix_chart = (
            alt.Chart(kpi_view)
            .mark_arc(innerRadius=55)
            .encode(
                theta=alt.Theta("projects_completed:Q", stack=True),
                color=alt.Color("vendor_name:N", legend=alt.Legend(title="Vendor")),
                tooltip=["vendor_name", "projects_completed", "on_time_pct"],
            )
            .properties(height=220, title="Project mix by vendor")
        )
        st.altair_chart(mix_chart, use_container_width=True)

        ontime_chart = (
            alt.Chart(kpi_view.sort_values("on_time_pct", ascending=False))
            .mark_bar(cornerRadiusEnd=4, color="#f59e0b")
            .encode(
                x=alt.X("vendor_name:N", sort="-y", title="Vendor"),
                y=alt.Y("on_time_pct:Q", title="On-time %"),
                tooltip=["vendor_name", "on_time_pct", "avg_delay_days", "projects_completed"],
            )
            .properties(height=220, title="On-time delivery by vendor")
            .interactive()
        )
        st.altair_chart(ontime_chart, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    g3, g4 = st.columns(2)
    with g3:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Cost variance distribution</div>', unsafe_allow_html=True)
        hist = (
            alt.Chart(df_v)
            .mark_bar(color="#22c55e", opacity=0.75)
            .encode(
                x=alt.X("cost_variance_pct:Q", bin=alt.Bin(maxbins=40), title="Cost variance %"),
                y=alt.Y("count():Q", title="Projects"),
                tooltip=[alt.Tooltip("count():Q", title="Projects")],
            )
            .properties(height=300)
        )
        st.altair_chart(hist, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with g4:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Estimated vs actual cost</div>', unsafe_allow_html=True)
        scat_df = sample_for_scatter(df_v, 8000)
        scatter = (
            alt.Chart(scat_df)
            .mark_circle(size=40, opacity=0.35, color="#ec4899")
            .encode(
                x=alt.X("estimated_cost:Q", title="Estimated cost", scale=alt.Scale(zero=False)),
                y=alt.Y("actual_cost:Q", title="Actual cost", scale=alt.Scale(zero=False)),
                color=alt.Color("vendor_name:N", legend=alt.Legend(title="Vendor")),
                tooltip=["vendor_name", "project_type", "estimated_cost", "actual_cost", "cost_variance_pct", "delay_days"],
            )
            .properties(height=300)
            .interactive()
        )
        st.altair_chart(scatter, use_container_width=True)
        st.caption("Sampled to 8,000 points for smooth interactivity.")
        st.markdown("</div>", unsafe_allow_html=True)

    heat = (
        df_v.assign(project_month=df_v["project_date"].dt.month)
        .groupby(["project_type", "project_month"], as_index=False)
        .agg(avg_delay=("delay_days", "mean"), projects=("vendor_name", "count"))
    )
    heat_chart = (
        alt.Chart(heat)
        .mark_rect()
        .encode(
            x=alt.X("project_month:O", title="Month"),
            y=alt.Y("project_type:N", title="Project type"),
            color=alt.Color("avg_delay:Q", scale=alt.Scale(scheme="reds"), title="Avg delay (d)"),
            tooltip=["project_type", "project_month", "avg_delay", "projects"],
        )
        .properties(height=280, title="Heatmap: average delay by type × month")
    )
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">Delay heatmap</div>', unsafe_allow_html=True)
    st.altair_chart(heat_chart, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    ratio = monthly.assign(ratio=monthly["actual_cost"] / monthly["estimated_cost"].replace(0, np.nan))
    ratio_chart = (
        alt.Chart(ratio)
        .mark_line(point=True, color="#6366f1")
        .encode(
            x=alt.X("month:N", title="Month"),
            y=alt.Y("ratio:Q", title="Actual / estimated"),
            tooltip=["month", alt.Tooltip("ratio:Q", format=".3f"), "estimated_cost", "actual_cost"],
        )
        .properties(height=240, title="Execution ratio trend (actual ÷ estimated)")
        .interactive()
    )
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">Execution ratio trend</div>', unsafe_allow_html=True)
    st.altair_chart(ratio_chart, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.subheader("Analytics (Power BI style)")
    p1, p2 = st.columns(2)
    type_mix = df_filt.groupby("project_type", as_index=False).agg(projects=("vendor_name", "count"))
    with p1:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Project mix by type</div>', unsafe_allow_html=True)
        donut = (
            alt.Chart(type_mix)
            .mark_arc(innerRadius=60)
            .encode(
                theta=alt.Theta("projects:Q"),
                color=alt.Color("project_type:N", legend=alt.Legend(title="Type")),
                tooltip=["project_type", "projects"],
            )
            .properties(height=300)
        )
        st.altair_chart(donut, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    loc_top = (
        df_filt.groupby("project_location", as_index=False)
        .agg(actual_spend=("actual_cost", "sum"))
        .sort_values("actual_spend", ascending=False)
        .head(10)
    )
    with p2:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Top locations by actual spend</div>', unsafe_allow_html=True)
        loc_bars = (
            alt.Chart(loc_top)
            .mark_bar(cornerRadiusEnd=3, color="#0ea5e9")
            .encode(
                y=alt.Y("project_location:N", sort="-x", title="Location"),
                x=alt.X("actual_spend:Q", title="Actual spend"),
                tooltip=["project_location", alt.Tooltip("actual_spend:Q", format=",.0f")],
            )
            .properties(height=300)
        )
        st.altair_chart(loc_bars, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    p3, p4 = st.columns(2)
    box_df = sample_for_scatter(df_filt, 5000)
    with p3:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Cost variance by on-time status</div>', unsafe_allow_html=True)
        box = (
            alt.Chart(box_df)
            .mark_boxplot(extent="min-max", median={"color": "#111827"}, outliers=False)
            .encode(
                x=alt.X("on_time_flag:N", title="On-time (1=yes)"),
                y=alt.Y("cost_variance_pct:Q", title="Cost variance %"),
                color=alt.Color("on_time_flag:N", legend=None),
                tooltip=["on_time_flag", alt.Tooltip("cost_variance_pct:Q", format=".2f")],
            )
            .properties(height=300)
        )
        st.altair_chart(box, use_container_width=True)
        st.caption("Sampled to 5,000 rows for responsiveness.")
        st.markdown("</div>", unsafe_allow_html=True)

    vendor_matrix = (
        df_filt.groupby(["vendor_name", "project_type"], as_index=False)
        .agg(avg_variance=("cost_variance_pct", "mean"), projects=("vendor_name", "count"))
    )
    with p4:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Vendor × type performance matrix</div>', unsafe_allow_html=True)
        matrix = (
            alt.Chart(vendor_matrix)
            .mark_circle()
            .encode(
                x=alt.X("project_type:N", title="Project type"),
                y=alt.Y("vendor_name:N", title="Vendor"),
                size=alt.Size("projects:Q", title="Projects"),
                color=alt.Color("avg_variance:Q", scale=alt.Scale(scheme="redblue"), title="Avg variance %"),
                tooltip=["vendor_name", "project_type", "projects", alt.Tooltip("avg_variance:Q", format=".2f")],
            )
            .properties(height=320)
        )
        st.altair_chart(matrix, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.subheader("Model Quality")
    q1, q2, q3 = st.columns(3)
    q1.metric("Cost MAE", f"{metrics['cost_model']['MAE']:.0f}")
    q1.metric("Cost MAPE", f"{metrics['cost_model']['MAPE_percent']:.2f}%")
    q2.metric("Timeline MAE (days)", f"{metrics['timeline_model']['MAE_days']:.2f}")
    q2.metric("Timeline R2", f"{metrics['timeline_model']['R2']:.3f}")
    q3.metric("Vendor Top-1", f"{metrics['vendor_model']['top1_accuracy'] * 100:.2f}%")
    q3.metric("Vendor Top-3", f"{metrics['vendor_model']['top3_accuracy'] * 100:.2f}%")

if menu == "Vendors":
    st.subheader("Vendor Leaderboard")
    show_cols = [
        "vendor_name",
        "projects_completed",
        "avg_cost_variance_pct",
        "avg_delay_days",
        "on_time_pct",
        "cost_score",
        "time_score",
        "experience_score",
        "vendor_score",
    ]
    if len(kpi_view) == 0:
        st.warning("No rows match the current filters, so vendor KPIs cannot be computed.")
    else:
        st.dataframe(kpi_view[show_cols].sort_values("vendor_score", ascending=False), use_container_width=True)
    st.caption("Score = 0.4 * Cost Score + 0.4 * Time Score + 0.2 * Experience Score")

    if len(kpi_view) > 0:
        v1, v2 = st.columns(2)
        with v1:
            st.markdown('<div class="chart-card">', unsafe_allow_html=True)
            st.markdown('<div class="chart-title">Score components</div>', unsafe_allow_html=True)
            comp = (
                alt.Chart(kpi_view)
                .transform_fold(["cost_score", "time_score", "experience_score"], as_=["component", "value"])
                .mark_bar(cornerRadiusEnd=3)
                .encode(
                    x=alt.X("vendor_name:N", sort="-y", title="Vendor"),
                    y=alt.Y("value:Q", title="Score (0–100)"),
                    color=alt.Color(
                        "component:N",
                        scale=alt.Scale(domain=["cost_score", "time_score", "experience_score"], range=["#22c55e", "#f59e0b", "#6366f1"]),
                        legend=alt.Legend(title="Component"),
                    ),
                    tooltip=["vendor_name", "component:N", "value:Q"],
                )
                .properties(height=320)
            )
            st.altair_chart(comp, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        with v2:
            st.markdown('<div class="chart-card">', unsafe_allow_html=True)
            st.markdown('<div class="chart-title">Project volume</div>', unsafe_allow_html=True)
            vol = (
                alt.Chart(kpi_view)
                .mark_bar(cornerRadiusEnd=4, color="#0ea5e9")
                .encode(
                    x=alt.X("vendor_name:N", sort="-y", title="Vendor"),
                    y=alt.Y("projects_completed:Q", title="Projects completed"),
                    tooltip=["vendor_name", "projects_completed", "vendor_score"],
                )
                .properties(height=320)
                .interactive()
            )
            st.altair_chart(vol, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

if menu == "Forecast":
    st.subheader("New Project Forecast")
    base_df = df_filt if len(df_filt) > 0 else df
    locations = sorted(base_df["project_location"].dropna().unique().tolist())
    project_types = sorted(base_df["project_type"].dropna().unique().tolist())
    vendors = sorted(base_df["vendor_name"].dropna().unique().tolist())

    f1, f2, f3 = st.columns(3)
    with f1:
        project_location = st.selectbox("Project Location", locations, index=0)
        project_type = st.selectbox("Project Type", project_types, index=0)
    with f2:
        project_month = st.number_input("Project Month", min_value=1, max_value=12, value=6, step=1)
        estimated_cost = st.number_input("Estimated Cost", min_value=50_000.0, value=750_000.0, step=10_000.0)
    with f3:
        vendor_name = st.selectbox("Vendor For Cost/Timeline Forecast", vendors, index=0)

    if "forecast_cache" not in st.session_state:
        st.session_state.forecast_cache = None

    if st.button("Run Forecast", type="primary"):
        base_input = {
            "project_location": project_location,
            "project_type": project_type,
            "project_month": int(project_month),
            "estimated_cost": float(estimated_cost),
        }
        pred_input = pd.DataFrame([{**base_input, "vendor_name": vendor_name}])
        pred_cost = cost_model.predict(pred_input)[0]
        pred_time = timeline_model.predict(pred_input)[0]

        vendor_input = pd.DataFrame([base_input])
        vendor_probs = vendor_model.predict_proba(vendor_input)[0]
        classes = vendor_model.named_steps["clf"].classes_
        top_idx = np.argsort(vendor_probs)[::-1][:8]
        top_reco = pd.DataFrame(
            {
                "recommended_vendor": [classes[i] for i in top_idx],
                "confidence_pct": [round(float(vendor_probs[i] * 100), 2) for i in top_idx],
            }
        )
        st.session_state.forecast_cache = {
            "pred_cost": float(pred_cost),
            "pred_time": float(pred_time),
            "top_reco": top_reco,
            "inputs": base_input,
            "selected_vendor": vendor_name,
        }

    fc = st.session_state.forecast_cache
    if fc:
        r1, r2 = st.columns(2)
        r1.metric("Predicted Actual Cost", f"${fc['pred_cost']:,.0f}")
        r2.metric("Predicted Actual Timeline", f"{fc['pred_time']:.1f} days")
        st.markdown("**Top Vendor Recommendations**")
        st.dataframe(fc["top_reco"].head(8), use_container_width=True)

        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Recommendation confidence</div>', unsafe_allow_html=True)
        bar = (
            alt.Chart(fc["top_reco"].head(8))
            .mark_bar(cornerRadiusEnd=4, color="#22c55e")
            .encode(
                x=alt.X("recommended_vendor:N", sort="-y", title="Vendor"),
                y=alt.Y("confidence_pct:Q", title="Confidence %"),
                tooltip=["recommended_vendor", "confidence_pct"],
            )
            .properties(height=280)
            .interactive()
        )
        st.altair_chart(bar, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        if st.button("Clear forecast"):
            st.session_state.forecast_cache = None
            st.rerun()

