from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


LOG_FILE = Path("logs/predictions.jsonl")


st.set_page_config(
    page_title="Churn Monitoring",
    page_icon="📈",
    layout="wide",
)

st.title("Customer Churn Monitoring")
st.caption("Production prediction monitoring")


if not LOG_FILE.exists():
    st.warning(
        "No prediction logs found. "
        "Make predictions through the application first."
    )
    st.stop()


records = []

with LOG_FILE.open(
    "r",
    encoding="utf-8",
) as file:
    for line in file:
        line = line.strip()

        if line:
            records.append(json.loads(line))


if not records:
    st.warning("Prediction log is empty.")
    st.stop()


df = pd.DataFrame(records)

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce",
)

df["churn_probability"] = pd.to_numeric(
    df["churn_probability"],
    errors="coerce",
)

df["latency_ms"] = pd.to_numeric(
    df["latency_ms"],
    errors="coerce",
)

df["prediction"] = pd.to_numeric(
    df["prediction"],
    errors="coerce",
)


# --------------------------------------------------
# KPI section
# --------------------------------------------------

st.subheader("Overview")

total_predictions = len(df)

churn_rate = (
    df["prediction"].mean()
    if total_predictions
    else 0
)

avg_probability = (
    df["churn_probability"].mean()
    if total_predictions
    else 0
)

avg_latency = (
    df["latency_ms"].mean()
    if df["latency_ms"].notna().any()
    else 0
)


col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Predictions",
    f"{total_predictions:,}",
)

col2.metric(
    "Predicted Churn Rate",
    f"{churn_rate * 100:.2f}%",
)

col3.metric(
    "Average Churn Probability",
    f"{avg_probability * 100:.2f}%",
)

col4.metric(
    "Average Latency",
    f"{avg_latency:.2f} ms",
)


# --------------------------------------------------
# Dataset metrics
# --------------------------------------------------

st.subheader("Dataset Activity")

dataset_summary = (
    df.groupby("dataset")
    .agg(
        predictions=("prediction", "count"),
        churn_rate=("prediction", "mean"),
        avg_probability=(
            "churn_probability",
            "mean",
        ),
        avg_latency_ms=(
            "latency_ms",
            "mean",
        ),
    )
    .reset_index()
)

dataset_summary["churn_rate"] *= 100
dataset_summary["avg_probability"] *= 100

st.dataframe(
    dataset_summary,
    use_container_width=True,
    hide_index=True,
)


# --------------------------------------------------
# Probability distribution
# --------------------------------------------------

st.subheader("Churn Probability Distribution")

st.bar_chart(
    df["churn_probability"],
)


# --------------------------------------------------
# Prediction history
# --------------------------------------------------

st.subheader("Recent Predictions")

recent = df.sort_values(
    "timestamp",
    ascending=False,
).head(20)

st.dataframe(
    recent[
        [
            "timestamp",
            "dataset",
            "prediction",
            "churn_probability",
            "threshold",
            "latency_ms",
        ]
    ],
    use_container_width=True,
    hide_index=True,
)