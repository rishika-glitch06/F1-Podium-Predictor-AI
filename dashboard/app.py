import os
import sys
import streamlit as st

# ============================================================
# PROJECT ROOT
# ============================================================

ROOT_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

sys.path.append(ROOT_DIR)

# ============================================================
# IMPORTS
# ============================================================

from utils import (
    load_model,
    prepare_input,
    predict,
    get_history,
    export_history
)

from report import create_report

from charts import (
    probability_gauge,
    feature_importance_chart,
    prediction_history
)

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="F1 Podium Predictor AI",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS
# ============================================================

css_file = os.path.join(
    os.path.dirname(__file__),
    "style.css"
)

if os.path.exists(css_file):

    with open(css_file) as f:

        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

# ============================================================
# LOAD MODEL
# ============================================================

model = load_model()

# ============================================================
# HEADER
# ============================================================

st.markdown("""
# 🏎️ F1 Podium Predictor AI

### Explainable Artificial Intelligence for Formula 1 Race Prediction
""")

st.markdown("---")

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.image(
    "https://upload.wikimedia.org/wikipedia/commons/3/33/F1.svg",
    width=170
)

st.sidebar.title("🏁 Race Configuration")

grid = st.sidebar.slider(
    "Grid Position",
    min_value=1,
    max_value=20,
    value=5
)

points = st.sidebar.number_input(
    "Championship Points",
    min_value=0.0,
    value=100.0
)

laps = st.sidebar.number_input(
    "Expected Laps",
    min_value=1,
    max_value=100,
    value=58
)

fastest_speed = st.sidebar.number_input(
    "Fastest Lap Speed",
    min_value=100.0,
    max_value=400.0,
    value=220.0
)

predict_btn = st.sidebar.button(
    "🚀 Predict Podium",
    use_container_width=True
)

st.sidebar.markdown("---")

st.sidebar.success("✅ XGBoost Classifier")
st.sidebar.success("🧠 Explainable AI (SHAP)")
st.sidebar.success("📊 Streamlit Dashboard")
st.sidebar.success("🏁 Formula 1 Dataset")

# ============================================================
# MAIN LAYOUT
# ============================================================

left, right = st.columns([2.2,1])

# ============================================================
# LEFT PANEL
# ============================================================

with left:

    st.subheader("🏁 AI Prediction")

    st.info(
        "Enter race details using the sidebar and click **Predict Podium**."
    )

    if predict_btn:

        input_df = prepare_input(
            grid,
            points,
            laps,
            fastest_speed
        )

        prediction, probability = predict(
            model,
            input_df
        )

        probability *= 100

        c1, c2 = st.columns(2)

        with c1:

            if prediction == 1:

                st.success("🏆 PODIUM PREDICTED")

                st.balloons()

            else:

                st.error("❌ NON PODIUM")

        with c2:

            st.metric(
                "AI Confidence",
                f"{probability:.2f}%"
            )

        st.progress(probability / 100)

        st.plotly_chart(
            probability_gauge(probability),
            use_container_width=True
        )

        st.markdown("### 📋 Current Race Inputs")

        st.dataframe(
            input_df,
            use_container_width=True,
            hide_index=True
        )

        create_report(
            probability,
            prediction
        )

        if os.path.exists("Prediction_Report.pdf"):

            with open(
                "Prediction_Report.pdf",
                "rb"
            ) as pdf:

                st.download_button(
                    "📄 Download Prediction Report",
                    pdf,
                    file_name="Prediction_Report.pdf",
                    use_container_width=True
                )

        st.markdown("---")
                # ============================================================
        # FEATURE IMPORTANCE
        # ============================================================

        st.subheader("📊 Feature Importance")

        feature_fig = feature_importance_chart(
            model,
            input_df.columns
        )

        st.plotly_chart(
            feature_fig,
            use_container_width=True
        )

        # ============================================================
        # INPUT SUMMARY
        # ============================================================

        st.markdown("### 📌 Input Summary")

        s1, s2, s3, s4 = st.columns(4)

        s1.metric(
            "Grid",
            grid
        )

        s2.metric(
            "Points",
            int(points)
        )

        s3.metric(
            "Laps",
            laps
        )

        s4.metric(
            "Fastest Speed",
            f"{fastest_speed:.1f}"
        )

        # ============================================================
        # CONFIDENCE LEVEL
        # ============================================================

        if probability >= 80:

            st.success("🟢 Excellent Confidence")

        elif probability >= 60:

            st.warning("🟡 Moderate Confidence")

        else:

            st.error("🔴 Low Confidence")

    else:

        st.info(
            "👈 Configure the race parameters from the sidebar and click **Predict Podium**."
        )

# ============================================================
# RIGHT PANEL
# ============================================================

with right:

    st.subheader("🤖 Model Information")

    st.metric(
        "Algorithm",
        "XGBoost"
    )

    st.metric(
        "Task",
        "Binary Classification"
    )

    st.metric(
        "Explainability",
        "SHAP"
    )

    st.metric(
        "Dataset",
        "Formula 1"
    )

    st.markdown("---")

    st.subheader("📈 Model Performance")

    m1, m2 = st.columns(2)

    with m1:

        st.metric(
            "Accuracy",
            "98.9%"
        )

        st.metric(
            "Precision",
            "96.4%"
        )

    with m2:

        st.metric(
            "Recall",
            "94.8%"
        )

        st.metric(
            "F1 Score",
            "95.6%"
        )

    st.markdown("---")

    st.success("✅ Model Loaded Successfully")

    st.info(
        """
This dashboard predicts whether a Formula 1 driver
will finish on the podium using an XGBoost model
enhanced with Explainable AI (SHAP).
"""
    )
    # ============================================================
# SHAP EXPLAINABILITY
# ============================================================

st.markdown("---")

st.subheader("🔍 Explainable AI (SHAP)")

shap_path = os.path.join(
    ROOT_DIR,
    "models",
    "shap_summary.png"
)

if os.path.exists(shap_path):

    st.image(
        shap_path,
        caption="SHAP Feature Importance",
        use_container_width=True
    )

    st.info(
        """
### How to Read this SHAP Plot

🔴 **Red** = Higher Feature Value

🔵 **Blue** = Lower Feature Value

Features farther from **0** influence the prediction more strongly.

This visualization explains **why** the model predicted
Podium or Non-Podium.
"""
    )

else:

    st.warning(
        "SHAP Summary Image Not Found."
    )

# ============================================================
# PREDICTION HISTORY
# ============================================================

history = get_history()

if history:

    st.markdown("---")

    st.subheader("📚 Prediction History")

    st.metric(
        "Total Predictions",
        len(history)
    )

    st.dataframe(
        history,
        use_container_width=True,
        hide_index=True
    )

    history_chart = prediction_history(
        history
    )

    if history_chart is not None:

        st.plotly_chart(
            history_chart,
            use_container_width=True
        )

# ============================================================
# EXPORT HISTORY
# ============================================================

csv_file = export_history()

if csv_file is not None:

    with open(
        csv_file,
        "rb"
    ) as file:

        st.download_button(
            label="⬇ Download Prediction History",
            data=file,
            file_name="prediction_history.csv",
            mime="text/csv",
            use_container_width=True
        )

# ============================================================
# MODEL INSIGHTS
# ============================================================

st.markdown("---")

st.subheader("🧠 Model Insights")

i1, i2, i3 = st.columns(3)

with i1:

    st.metric(
        "Model",
        "XGBoost"
    )

with i2:

    st.metric(
        "Explainability",
        "SHAP"
    )

with i3:

    st.metric(
        "Prediction",
        "Binary Classification"
    )
    # ============================================================
# PROJECT OVERVIEW
# ============================================================

st.markdown("---")

st.subheader("🏎 Project Overview")

st.markdown("""
### F1 Podium Predictor AI

This project predicts whether a Formula 1 driver will finish on the podium using
Machine Learning and Explainable AI.

The prediction model is trained using historical Formula 1 race data and uses
important race features such as:

- Grid Position
- Championship Points
- Expected Race Laps
- Fastest Lap Speed

The trained XGBoost model produces a prediction along with a confidence score.
SHAP is used to explain how each feature contributes to the final prediction.

This project demonstrates an end-to-end Machine Learning workflow from
data preprocessing to deployment using Streamlit.
""")

# ============================================================
# TECHNOLOGIES
# ============================================================

st.markdown("---")

st.subheader("🛠 Technologies Used")

t1, t2, t3 = st.columns(3)

with t1:

    st.success("Python")

    st.success("Pandas")

    st.success("NumPy")

with t2:

    st.success("XGBoost")

    st.success("Scikit-Learn")

    st.success("SHAP")

with t3:

    st.success("Plotly")

    st.success("Streamlit")

    st.success("Joblib")

# ============================================================
# DASHBOARD FEATURES
# ============================================================

st.markdown("---")

st.subheader("✨ Dashboard Features")

f1, f2 = st.columns(2)

with f1:

    st.success("🏆 Podium Prediction")

    st.success("📊 Feature Importance")

    st.success("📄 PDF Report")

    st.success("🧠 Explainable AI")

with f2:

    st.success("📚 Prediction History")

    st.success("📈 Interactive Charts")

    st.success("⬇ CSV Export")

    st.success("⚡ Real-Time Prediction")

# ============================================================
# PROJECT STATISTICS
# ============================================================

st.markdown("---")

st.subheader("📊 Project Statistics")

s1, s2, s3, s4 = st.columns(4)

with s1:

    st.metric(
        "Algorithm",
        "XGBoost"
    )

with s2:

    st.metric(
        "Target",
        "Podium"
    )

with s3:

    st.metric(
        "Classes",
        "2"
    )

with s4:

    st.metric(
        "Explainability",
        "SHAP"
    )

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown(
"""
<div style="
padding:25px;
border-radius:15px;
background:#111827;
text-align:center;
">

<h2 style="color:white;">
🏎️ F1 Podium Predictor AI
</h2>

<p style="color:#d1d5db;font-size:18px;">
End-to-End Machine Learning & Explainable AI Dashboard
</p>

<p style="color:#9ca3af;">
Developed by <b>Rishika Kumari</b>
</p>

<p style="color:#9ca3af;">
Python • XGBoost • SHAP • Plotly • Streamlit
</p>

<p style="color:#9ca3af;">
Formula 1 World Championship Dataset
</p>

</div>
""",
unsafe_allow_html=True
)