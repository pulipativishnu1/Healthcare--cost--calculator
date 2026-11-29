"""Blue-themed Python (Streamlit) frontend for Healthcare Insurance Cost Calculator."""

import json
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Healthcare Cost Calculator",
    page_icon="💙",
    layout="wide",
)

# Pure Blue Theme Styling
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #EBF3FE 0%, #DCEBFE 100%);
        color: #0A2540;
    }
    .blue-header {
        background: linear-gradient(90deg, #0D47A1 0%, #1976D2 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 14px rgba(13, 71, 161, 0.25);
    }
    .blue-header h1 {
        color: #FFFFFF;
        margin: 0;
        font-size: 2rem;
    }
    .blue-header p {
        color: #BBDEFB;
        margin: 0.3rem 0 0 0;
        font-size: 1rem;
    }
    .blue-card {
        background-color: #FFFFFF;
        border-left: 6px solid #1565C0;
        border-radius: 10px;
        padding: 1.1rem 1.3rem;
        box-shadow: 0 2px 10px rgba(21, 101, 192, 0.12);
        margin-bottom: 1rem;
    }
    .blue-card-label {
        color: #1565C0;
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .blue-card-value {
        color: #0D47A1;
        font-size: 1.9rem;
        font-weight: 800;
        margin-top: 0.2rem;
    }
    section[data-testid="stSidebar"] {
        background-color: #D6E6FC;
    }
    div.stButton > button {
        background-color: #1565C0;
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        font-weight: 600;
    }
    div.stButton > button:hover {
        background-color: #0D47A1;
        color: #FFFFFF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

FEATURE_COLUMNS = [
    "age",
    "sex",
    "bmi",
    "children",
    "smoker",
    "region_northeast",
    "region_northwest",
    "region_southeast",
    "region_southwest",
]


@st.cache_resource
def load_models_and_metrics():
    """Load trained Linear Regression & Random Forest models and evaluation metrics."""
    lr_path = os.path.join("models", "linear_regression.pkl")
    rf_path = os.path.join("models", "random_forest.pkl")
    metrics_path = os.path.join("models", "model_metrics.json")

    if not (os.path.exists(lr_path) and os.path.exists(rf_path)):
        return None, None, None

    lr_model = joblib.load(lr_path)
    rf_model = joblib.load(rf_path)
    metrics = None
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return lr_model, rf_model, metrics


def build_feature_row(age: int, bmi: float, smoker: str, region: str, sex: str, children: int) -> pd.DataFrame:
    """Convert user inputs into the 9-feature DataFrame expected by the trained models."""
    row = {
        "age": int(age),
        "sex": 1 if sex == "Male" else 0,
        "bmi": float(bmi),
        "children": int(children),
        "smoker": 1 if smoker == "Yes" else 0,
        "region_northeast": 1 if region == "northeast" else 0,
        "region_northwest": 1 if region == "northwest" else 0,
        "region_southeast": 1 if region == "southeast" else 0,
        "region_southwest": 1 if region == "southwest" else 0,
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def compute_cost_breakdown(lr_model, input_df: pd.DataFrame, predicted_cost: float) -> pd.DataFrame:
    """Compute interpretable factor contributions scaled to the selected model's prediction."""
    coefs = dict(zip(FEATURE_COLUMNS, lr_model.coef_))
    row = input_df.iloc[0]

    age_contrib = max(0.0, coefs["age"] * row["age"])
    bmi_contrib = max(0.0, coefs["bmi"] * row["bmi"])
    smoker_contrib = max(0.0, coefs["smoker"] * row["smoker"])
    children_contrib = max(0.0, coefs["children"] * row["children"])

    region_cols = ["region_northeast", "region_northwest", "region_southeast", "region_southwest"]
    region_val = sum(coefs[c] * row[c] for c in region_cols)
    base_and_region = max(500.0, predicted_cost - (age_contrib + bmi_contrib + smoker_contrib + children_contrib))

    items = [
        ("Age Factor", age_contrib),
        ("BMI Factor", bmi_contrib),
        ("Smoking Impact", smoker_contrib),
        ("Dependents", children_contrib),
        ("Base & Region", base_and_region + max(0.0, region_val) * 0.1),
    ]
    total_raw = sum(v for _, v in items) or 1.0
    scale = predicted_cost / total_raw

    breakdown_df = pd.DataFrame(
        [
            {
                "Cost Component": name,
                "Estimated Amount ($)": round(val * scale, 2),
                "Share (%)": round((val * scale / predicted_cost) * 100, 1) if predicted_cost > 0 else 0.0,
            }
            for name, val in items
        ]
    )
    return breakdown_df


def plot_blue_breakdown(breakdown_df: pd.DataFrame, lr_pred: float, rf_pred: float):
    """Render pure-blue Matplotlib charts for visual cost breakdown and model comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), facecolor="#FFFFFF")

    blue_palette = ["#0D47A1", "#1565C0", "#1E88E5", "#42A5F5", "#90CAF9"]
    bars = ax1.barh(
        breakdown_df["Cost Component"],
        breakdown_df["Estimated Amount ($)"],
        color=blue_palette[: len(breakdown_df)],
        edgecolor="#0A2540",
        linewidth=0.6,
    )
    ax1.invert_yaxis()
    ax1.set_title("Visual Cost Breakdown ($)", color="#0D47A1", fontweight="bold", pad=10)
    ax1.set_xlabel("Estimated Cost ($)", color="#0A2540")
    ax1.set_facecolor("#F5F9FF")
    ax1.grid(axis="x", linestyle="--", alpha=0.4, color="#64B5F6")
    for bar in bars:
        width = bar.get_width()
        ax1.text(
            width + max(breakdown_df["Estimated Amount ($)"]) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"${width:,.0f}",
            va="center",
            color="#0A2540",
            fontsize=9,
            fontweight="bold",
        )

    models = ["Linear Regression", "Random Forest"]
    values = [lr_pred, rf_pred]
    comp_bars = ax2.bar(models, values, color=["#42A5F5", "#0D47A1"], width=0.5, edgecolor="#0A2540")
    ax2.set_title("Model Prediction Comparison ($)", color="#0D47A1", fontweight="bold", pad=10)
    ax2.set_ylabel("Annual Charges ($)", color="#0A2540")
    ax2.set_facecolor("#F5F9FF")
    ax2.grid(axis="y", linestyle="--", alpha=0.4, color="#64B5F6")
    for bar in comp_bars:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + max(values) * 0.02,
            f"${h:,.2f}",
            ha="center",
            color="#0A2540",
            fontsize=10,
            fontweight="bold",
        )

    plt.tight_layout()
    return fig


st.markdown(
    """
    <div class="blue-header">
        <h1>Healthcare Insurance Cost Calculator</h1>
        <p>Predict annual medical insurance charges with Linear Regression &amp; Random Forest Regression</p>
    </div>
    """,
    unsafe_allow_html=True,
)

lr_model, rf_model, metrics = load_models_and_metrics()
if lr_model is None or rf_model is None:
    st.error(
        "Trained model files were not found in `models/`. "
        "Please run `python src/train_models.py` first to generate the models."
    )
    st.stop()

with st.sidebar:
    st.markdown("### Patient & Policy Inputs")
    age = st.slider("Age (years)", min_value=18, max_value=64, value=30, step=1)
    bmi = st.slider("BMI (Body Mass Index)", min_value=15.0, max_value=55.0, value=27.9, step=0.1)
    smoker = st.radio("Smoking Status", options=["No", "Yes"], horizontal=True)
    region = st.selectbox(
        "Region",
        options=["northeast", "northwest", "southeast", "southwest"],
        index=3,
    )
    model_choice = st.selectbox(
        "Primary Prediction Model",
        options=["Random Forest Regression", "Linear Regression"],
        index=0,
    )
    show_visual_breakdown = st.checkbox("Show Visual Cost Breakdown", value=True)

    with st.expander("Additional Optional Inputs"):
        sex = st.selectbox("Sex", options=["Female", "Male"], index=0)
        children = st.slider("Number of Children / Dependents", min_value=0, max_value=5, value=0, step=1)

input_df = build_feature_row(age, bmi, smoker, region, sex, children)
lr_pred = max(0.0, float(lr_model.predict(input_df)[0]))
rf_pred = max(0.0, float(rf_model.predict(input_df)[0]))
selected_pred = rf_pred if model_choice == "Random Forest Regression" else lr_pred

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(
        f"""
        <div class="blue-card">
            <div class="blue-card-label">Estimated Annual Cost ({model_choice.split()[0]})</div>
            <div class="blue-card-value">${selected_pred:,.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        f"""
        <div class="blue-card">
            <div class="blue-card-label">Estimated Monthly Cost</div>
            <div class="blue-card-value">${selected_pred / 12:,.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col3:
    r2_val = (
        metrics["random_forest"]["r2"]
        if (metrics and model_choice == "Random Forest Regression")
        else (metrics["linear_regression"]["r2"] if metrics else 0.0)
    )
    st.markdown(
        f"""
        <div class="blue-card">
            <div class="blue-card-label">Model R² Accuracy</div>
            <div class="blue-card-value">{r2_val:.2%}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

if show_visual_breakdown:
    st.markdown("### Visual Cost Breakdown")
    breakdown_df = compute_cost_breakdown(lr_model, input_df, selected_pred)
    fig = plot_blue_breakdown(breakdown_df, lr_pred, rf_pred)
    st.pyplot(fig, use_container_width=True)
    st.dataframe(breakdown_df, use_container_width=True, hide_index=True)

if metrics:
    st.markdown("### Model Evaluation Summary")
    eval_df = pd.DataFrame(
        [
            {
                "Model": "Linear Regression",
                "MAE ($)": metrics["linear_regression"]["mae"],
                "RMSE ($)": metrics["linear_regression"]["rmse"],
                "R² Score": metrics["linear_regression"]["r2"],
            },
            {
                "Model": "Random Forest Regression",
                "MAE ($)": metrics["random_forest"]["mae"],
                "RMSE ($)": metrics["random_forest"]["rmse"],
                "R² Score": metrics["random_forest"]["r2"],
            },
        ]
    )
    st.dataframe(eval_df, use_container_width=True, hide_index=True)
