import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import create_engine, text

st.set_page_config(page_title="Energy Price Dashboard", layout="wide")


@st.cache_resource
def _get_engine():
    host = os.getenv("POSTGRES_HOST", "postgres")
    port = os.getenv("POSTGRES_PORT", "5432")
    db = os.getenv("POSTGRES_DB", "energy")
    user = os.getenv("POSTGRES_USER", "energy")
    password = os.getenv("POSTGRES_PASSWORD", "energy")
    return create_engine(
        f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}",
        pool_pre_ping=True,
    )


@st.cache_data(ttl=60)
def fetch_live_prices():
    try:
        with _get_engine().connect() as conn:
            rows = conn.execute(text("""
                SELECT timestamp, price_eur_mwh
                FROM feature_store.feature_store
                WHERE timestamp >= NOW() - INTERVAL '48 hours'
                ORDER BY timestamp
            """)).fetchall()
        if not rows:
            return pd.DataFrame(columns=["timestamp", "price_eur_mwh"])
        df = pd.DataFrame(rows, columns=["timestamp", "price_eur_mwh"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df
    except Exception:
        return pd.DataFrame(columns=["timestamp", "price_eur_mwh"])


@st.cache_data(ttl=60)
def fetch_predictions_vs_actuals():
    try:
        with _get_engine().connect() as conn:
            rows = conn.execute(text("""
                SELECT f.timestamp, f.price_eur_mwh, p.predicted_price_eur_mwh
                FROM feature_store.feature_store f
                JOIN feature_store.predictions p ON p.prediction_for = f.timestamp
                WHERE f.timestamp >= NOW() - INTERVAL '48 hours'
                ORDER BY f.timestamp
            """)).fetchall()
        if not rows:
            return pd.DataFrame(
                columns=["timestamp", "price_eur_mwh", "predicted_price_eur_mwh"]
            )
        df = pd.DataFrame(
            rows, columns=["timestamp", "price_eur_mwh", "predicted_price_eur_mwh"]
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df
    except Exception:
        return pd.DataFrame(
            columns=["timestamp", "price_eur_mwh", "predicted_price_eur_mwh"]
        )


@st.cache_data(ttl=60)
def fetch_model_performance():
    try:
        with _get_engine().connect() as conn:
            rows = conn.execute(text("""
                SELECT date, model_version, mae, rmse, mape
                FROM feature_store.model_performance
                ORDER BY date, model_version
            """)).fetchall()
        if not rows:
            return pd.DataFrame(columns=["date", "model_version", "mae", "rmse", "mape"])
        return pd.DataFrame(rows, columns=["date", "model_version", "mae", "rmse", "mape"])
    except Exception:
        return pd.DataFrame(columns=["date", "model_version", "mae", "rmse", "mape"])


@st.cache_data(ttl=60)
def fetch_pipeline_hourly():
    try:
        with _get_engine().connect() as conn:
            rows = conn.execute(text("""
                SELECT date_trunc('hour', timestamp) AS hour, COUNT(*) AS row_count
                FROM feature_store.feature_store
                WHERE timestamp >= NOW() - INTERVAL '24 hours'
                GROUP BY 1
                ORDER BY 1
            """)).fetchall()
        if not rows:
            return pd.DataFrame(columns=["hour", "row_count"])
        df = pd.DataFrame(rows, columns=["hour", "row_count"])
        df["hour"] = pd.to_datetime(df["hour"], utc=True)
        return df
    except Exception:
        return pd.DataFrame(columns=["hour", "row_count"])


@st.cache_data(ttl=60)
def fetch_latest_row_ts():
    try:
        with _get_engine().connect() as conn:
            row = conn.execute(
                text("SELECT MAX(timestamp) FROM feature_store.feature_store")
            ).fetchone()
        return row[0] if row and row[0] else None
    except Exception:
        return None


@st.cache_data(ttl=60)
def fetch_model_info():
    try:
        with urllib.request.urlopen("http://api:8000/model-info", timeout=5) as resp:
            return json.loads(resp.read().decode())
    except Exception:
        return None


st.title("Energy Price Dashboard")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Live Prices", "Predictions vs Actuals", "Model Performance", "Pipeline Status"]
)

# ── TAB 1 ── Live Prices ───────────────────────────────────────────────────────
with tab1:
    st.header("Live Prices — Last 48 Hours")

    if st.button("Refresh", key="refresh_tab1"):
        st.rerun()

    df = fetch_live_prices()

    if df.empty:
        st.warning("No price data available yet.")
    else:
        latest_price = df.iloc[-1]["price_eur_mwh"]
        one_hour_ago_ts = df.iloc[-1]["timestamp"] - pd.Timedelta(hours=1)
        prev = df[df["timestamp"] <= one_hour_ago_ts]
        delta = (
            round(float(latest_price - prev.iloc[-1]["price_eur_mwh"]), 2)
            if not prev.empty else None
        )
        st.metric(
            label="Latest Price (EUR/MWh)",
            value=f"{latest_price:.2f}",
            delta=f"{delta:.2f}" if delta is not None else None,
        )

        fig = go.Figure(go.Scatter(
            x=df["timestamp"], y=df["price_eur_mwh"],
            mode="lines", name="Price (EUR/MWh)",
            line=dict(color="royalblue"),
        ))
        fig.update_layout(xaxis_title="Timestamp", yaxis_title="EUR/MWh", height=400)
        st.plotly_chart(fig, use_container_width=True)


# ── TAB 2 ── Predictions vs Actuals ───────────────────────────────────────────
with tab2:
    st.header("Predictions vs Actuals — Last 48 Hours")

    df = fetch_predictions_vs_actuals()

    if df.empty:
        st.info(
            "No predictions yet — trigger the hourly_prediction DAG in Airflow first"
        )
    else:
        clean = df.dropna(subset=["price_eur_mwh", "predicted_price_eur_mwh"])
        if not clean.empty:
            mae = (
                (clean["price_eur_mwh"] - clean["predicted_price_eur_mwh"])
                .abs()
                .mean()
            )
            st.metric("MAE (EUR/MWh)", f"{mae:.2f}")

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df["timestamp"], y=df["price_eur_mwh"],
            mode="lines", name="Actual", line=dict(color="royalblue"),
        ))
        fig.add_trace(go.Scatter(
            x=df["timestamp"], y=df["predicted_price_eur_mwh"],
            mode="lines", name="Predicted",
            line=dict(color="tomato", dash="dash"),
        ))
        fig.update_layout(xaxis_title="Timestamp", yaxis_title="EUR/MWh", height=400)
        st.plotly_chart(fig, use_container_width=True)


# ── TAB 3 ── Model Performance ─────────────────────────────────────────────────
with tab3:
    st.header("Model Performance Over Time")

    df = fetch_model_performance()

    if df.empty:
        st.info(
            "No performance data yet — the feedback_loop_dag runs daily at 06:00 UTC"
        )
    else:
        latest = df.iloc[-1]
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Latest MAE",
            f"{latest['mae']:.4f}" if pd.notna(latest["mae"]) else "N/A",
        )
        c2.metric(
            "Latest RMSE",
            f"{latest['rmse']:.4f}" if pd.notna(latest["rmse"]) else "N/A",
        )
        c3.metric(
            "Latest MAPE (%)",
            f"{latest['mape']:.2f}" if pd.notna(latest["mape"]) else "N/A",
        )

        fig = go.Figure()
        for version, grp in df.groupby("model_version"):
            fig.add_trace(go.Scatter(
                x=grp["date"], y=grp["mae"],
                mode="lines+markers", name=f"v{version}",
            ))
        fig.update_layout(xaxis_title="Date", yaxis_title="MAE (EUR/MWh)", height=400)
        st.plotly_chart(fig, use_container_width=True)


# ── TAB 4 ── Pipeline Status ───────────────────────────────────────────────────
with tab4:
    st.header("Pipeline Status")

    latest_ts = fetch_latest_row_ts()
    if latest_ts is None:
        st.error("Pipeline stalled — no data in feature store")
    else:
        now = datetime.now(timezone.utc)
        ts_aware = (
            latest_ts
            if latest_ts.tzinfo is not None
            else latest_ts.replace(tzinfo=timezone.utc)
        )
        age_h = (now - ts_aware).total_seconds() / 3600
        if age_h < 2:
            st.success("Pipeline healthy")
        else:
            st.error(f"Pipeline stalled — last row is {age_h:.1f} hours old")

    st.subheader("Rows per Hour (Last 24 Hours)")
    df = fetch_pipeline_hourly()
    if df.empty:
        st.warning("No data in the last 24 hours.")
    else:
        st.dataframe(
            df.rename(columns={"hour": "Hour (UTC)", "row_count": "Row Count"}),
            use_container_width=True,
        )

    st.subheader("Champion Model")
    info = fetch_model_info()
    if info is None:
        st.warning("Could not reach the API — model info unavailable")
    else:
        st.write(f"**Name:** {info.get('model_name', 'N/A')}")
        st.write(f"**Version:** {info.get('version', 'N/A')}")
        st.write(f"**Stage:** {info.get('stage', 'N/A')}")
        st.write(f"**Run ID:** {info.get('run_id', 'N/A')}")
