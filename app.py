import streamlit as st
import pandas as pd
import joblib
import json
import os

st.set_page_config(page_title="Dean's Dilemma – Placement Prediction", layout="centered")
st.title("🎓 Dean's Dilemma – Placement Prediction")

MODEL_FILE = "dean_model.pkl"
FEATURE_FILE = "feature_columns.json"

# ---- Load model ----
model = joblib.load(MODEL_FILE) if os.path.exists(MODEL_FILE) else None
if model is not None:
    st.success("✅ Model loaded successfully")
else:
    st.error("❌ Model file not found: " + MODEL_FILE)

# ---- Load feature list ----
feature_cols = None
if os.path.exists(FEATURE_FILE):
    with open(FEATURE_FILE, "r", encoding="utf-8") as f:
        feature_cols = json.load(f)

if not feature_cols:
    st.error("❌ Feature list not found or empty: " + FEATURE_FILE)
    st.stop()

st.header("Enter Candidate Academic Profile")

col1, col2 = st.columns(2)

with col1:
    S_test_score = st.number_input("S-Test Score", value=0.0)
    Percent_SSC = st.number_input("Percent_SSC", value=0.0)
    Percent_HSC = st.number_input("Percent_HSC", value=0.0)

with col2:
    Percent_Degree = st.number_input("Percent_Degree", value=0.0)
    Marks_BOCA = st.number_input("Marks_BOCA", value=0.0)
    Percent_MBA = st.number_input("Percent_MBA", value=0.0)

# 🔑 IMPORTANT:
# The keys below MUST match the column names used during training.
# Edit them if your training columns are slightly different.
input_df = pd.DataFrame([{
    "S-Test Score": S_test_score,
    "Percent_SSC": Percent_SSC,
    "Percent_HSC": Percent_HSC,
    "Percent_Degree": Percent_Degree,
    "Marks_BOCA": Marks_BOCA,
    "Percent_MBA": Percent_MBA
}])

st.subheader("Input Preview")
st.dataframe(input_df)

if st.button("🔍 Predict Placement"):
    if model is None:
        st.error("Model not loaded.")
    else:
        # Start from the 6-input dataframe
        X_pred = input_df.copy()

        # Ensure all features expected by the model are present.
        # For any feature not collected via UI, default to 0.
        for c in feature_cols:
            if c not in X_pred.columns:
                X_pred[c] = 0

        # Reorder columns to match training
        X_pred = X_pred[feature_cols]

        pred = model.predict(X_pred)[0]
        prob = None
        if hasattr(model, "predict_proba"):
            # Assuming class '1' = Placed, '0' = Not Placed
            prob = model.predict_proba(X_pred)[0][1]

        if int(pred) == 1:
            if prob is not None:
                st.success(f"✅ The candidate is LIKELY to be PLACED (Prob: {prob:.2f})")
            else:
                st.success("✅ The candidate is LIKELY to be PLACED")
        else:
            if prob is not None:
                st.error(f"⚠️ The candidate is UNLIKELY to be placed (Prob: {prob:.2f})")
            else:
                st.error("⚠️ The candidate is UNLIKELY to be placed")
