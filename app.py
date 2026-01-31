import streamlit as st
import pandas as pd
import pickle
import numpy as np

st.set_page_config(page_title="Dataset Difficulty Predictor", layout="centered")
st.title("📊 Dataset Difficulty & Learnability Prediction")
# ---------------- Load files ----------------
model = pickle.load(open("model.pkl", "rb"))
model_columns = pickle.load(open("columns.pkl", "rb"))

# ---------------- UI ----------------


st.subheader("🔢 Enter Dataset Properties")

num_samples = st.number_input("Number of Samples", min_value=1, value=1000)
num_features = st.number_input("Number of Features", min_value=1, value=20)
class_imbalance = st.slider("Class Imbalance (0–1)", 0.0, 1.0, 0.3)
entropy = st.slider("Entropy", 0.0, 5.0, 1.5)
missing_values = st.slider("Missing Values (%)", 0.0, 100.0, 10.0)
feature_variance = st.slider("Feature Variance", 0.0, 10.0, 1.2)

dataset_domain = st.selectbox("Dataset Domain", ["Finance", "Healthcare", "Education", "Sports"])
dataset_type = st.selectbox("Dataset Type",['TimeSeries', 'Image', 'Text', 'Tabular', 'Audio'])

# ---------------- Create input ----------------
input_df = pd.DataFrame([{
    "num_samples": num_samples,
    "num_features": num_features,
    "class_imbalance": class_imbalance,
    "entropy": entropy,
    "missing_values": missing_values,
    "feature_variance": feature_variance,
    "dataset_domain": dataset_domain,
    "dataset_type": dataset_type
}])

# One-hot encode
input_df = pd.get_dummies(
    input_df,
    columns=["dataset_domain", "dataset_type"],
    drop_first=False
)

# Align columns
input_df = input_df.reindex(columns=model_columns, fill_value=0)

# ---------------- Predict ----------------
if st.button("Predict Performance"):
    try:
        pred = model.predict(input_df)[0]

        label_map = {
            0: "Easy",
            1: "Medium",
            2: "Hard"
        }

        pred = label_map.get(pred, pred)

        st.success(f"📌 Predicted Dataset Difficulty: **{pred}**")

    except Exception as e:
        st.error("Prediction failed")
        st.exception(e)
