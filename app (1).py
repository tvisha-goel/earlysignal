"""
app.py
EarlySignal — an early-signal triage assistant (hackathon demo)

Run AFTER train_model.py has been run once:
    streamlit run app.py
"""

import joblib
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="EarlySignal", page_icon="🩺", layout="wide")

# ---------- Load saved artifacts ----------
model = joblib.load("model.joblib")
feature_names = joblib.load("feature_names.joblib")
examples = pd.read_csv("example_patients.csv")
full_df = pd.read_csv("full_dataset.csv")
feature_only_df = full_df[feature_names]

# A small, readable subset of features to expose as sliders in the demo UI.
# (All 30 still feed the model — these are just the ones a human adjusts live.)
KEY_FEATURES = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean concavity",
    "worst radius",
    "worst concavity",
]

TRIAGE_BANDS = [
    (0.0, 0.25, "Low", "#2e7d32"),
    (0.25, 0.5, "Monitor", "#f9a825"),
    (0.5, 0.75, "Investigate", "#ef6c00"),
    (0.75, 1.01, "Urgent", "#c62828"),
]


def get_triage(prob):
    for low, high, label, color in TRIAGE_BANDS:
        if low <= prob < high:
            return label, color
    return "Urgent", "#c62828"


def top_contributing_features(patient_row, n=5):
    """
    Simple, explainable 'why' signal for a hackathon demo:
    combine the model's global feature importance with how far this
    patient's value sits from the population mean (in std-dev units).
    Not SHAP, but transparent and easy to explain to judges.
    """
    importances = model.feature_importances_
    means = feature_only_df.mean()
    stds = feature_only_df.std()
    z_scores = (patient_row[feature_names] - means) / stds
    contribution_score = np.abs(z_scores.values) * importances
    contrib = pd.Series(contribution_score, index=feature_names)
    top = contrib.sort_values(ascending=False).head(n)
    direction = z_scores.loc[top.index].apply(lambda z: "above" if z > 0 else "below")
    return top, direction


# ---------- Sidebar: pick a patient ----------
st.sidebar.title("🩺 EarlySignal")
st.sidebar.caption("Early-signal triage assistant — hackathon demo")

mode = st.sidebar.radio("Patient input", ["Choose a preset example", "Adjust manually"])

if mode == "Choose a preset example":
    labels = []
    for i, row in examples.iterrows():
        risk_word = "High-risk example" if row["risk_label"] == 1 else "Low-risk example"
        labels.append(f"{risk_word} #{i+1}")
    choice = st.sidebar.selectbox("Pick a sample patient", labels)
    idx = labels.index(choice)
    patient = examples.iloc[idx][feature_names].copy()
else:
    st.sidebar.caption("Drag sliders to simulate a patient's lab/measurement values")
    patient = feature_only_df.mean().copy()  # start from population average
    for feat in KEY_FEATURES:
        lo, hi = float(feature_only_df[feat].min()), float(feature_only_df[feat].max())
        default = float(feature_only_df[feat].mean())
        patient[feat] = st.sidebar.slider(feat, lo, hi, default)

# ---------- Main tabs ----------
tab1, tab2, tab3 = st.tabs(["📊 Risk Score", "🔍 Data Explorer", "⚠️ About & Safety"])

# ===== TAB 1: Risk Score =====
with tab1:
    st.header("Risk Assessment")

    X_input = pd.DataFrame([patient[feature_names].values], columns=feature_names)
    prob = model.predict_proba(X_input)[0, 1]
    triage_label, triage_color = get_triage(prob)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.metric("Risk score", f"{prob*100:.1f}%")
        st.markdown(
            f"<div style='padding:12px;border-radius:8px;background-color:{triage_color};"
            f"color:white;text-align:center;font-size:20px;font-weight:bold;'>"
            f"{triage_label}</div>",
            unsafe_allow_html=True,
        )
        st.caption(
            "Triage bands: Low (0–25%) · Monitor (25–50%) · "
            "Investigate (50–75%) · Urgent (75–100%)"
        )

    with col2:
        st.subheader("What's driving this score?")
        top, direction = top_contributing_features(patient, n=5)
        for feat, score in top.items():
            d = direction[feat]
            st.write(f"**{feat}** — {d} the typical population average (contribution score: {score:.3f})")

    st.divider()
    st.subheader("Suggested follow-up (educational, not medical advice)")

    followup_table = {
        "Low": "Routine follow-up per standard screening schedule.",
        "Monitor": "Consider repeat testing at the next routine interval to confirm stability.",
        "Investigate": "Findings in this range are typically followed up with additional imaging or a specialist referral.",
        "Urgent": "Findings in this range typically warrant prompt specialist evaluation.",
    }
    st.info(followup_table[triage_label])
    st.caption(
        "⚠️ This is an educational hackathon demo, not a diagnosis or medical advice. "
        "See the Safety tab for details."
    )

# ===== TAB 2: Data Explorer =====
with tab2:
    st.header("Data Explorer — correlations across features")
    st.caption(
        "This dataset has 30 numeric features computed from digitized images of "
        "cell samples. Below: how they relate to each other and to risk."
    )

    st.subheader("Feature importance (what the model leans on most)")
    importances = pd.Series(model.feature_importances_, index=feature_names)
    top_importances = importances.sort_values(ascending=False).head(15)
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    sns.barplot(x=top_importances.values, y=top_importances.index, ax=ax1, color="#1f77b4")
    ax1.set_xlabel("Importance")
    st.pyplot(fig1)

    st.subheader("Correlation heatmap (top 15 features)")
    top_feats = top_importances.index.tolist()
    corr = feature_only_df[top_feats].corr()
    fig2, ax2 = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax2)
    st.pyplot(fig2)

# ===== TAB 3: About & Safety =====
with tab3:
    st.header("About EarlySignal")
    st.write(
        """
        **What this is:** A hackathon demo showing how a machine learning model
        can combine many measurements at once to flag risk patterns that might
        not be obvious from any single value alone — and explain *why* it
        flagged a given case.

        **What this is not:** A medical device, a diagnostic tool, or a
        treatment recommender. It is not validated for clinical use.
        """
    )
    st.warning(
        "⚠️ **Disclaimer:** This is educational software built for a hackathon. "
        "It is not a medical device and must not be used for real clinical "
        "decisions. The 'suggested follow-up' text is a generic educational "
        "description of typical next steps for a given risk band — it is not "
        "personalized medical advice and does not replace consultation with a "
        "qualified clinician."
    )
    st.write(
        """
        **Dataset:** Wisconsin Breast Cancer Diagnostic dataset (built into
        scikit-learn) — 30 numeric features computed from digitized images of
        breast-mass cell samples, labeled benign/malignant.

        **Model:** Random Forest classifier, trained with class balancing.
        """
    )
