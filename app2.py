import streamlit as st
import pickle
import numpy as np
from sklearn.exceptions import NotFittedError

# Page config
st.set_page_config(page_title="Parcel Cost Prediction")

st.title("📦 Parcel Cost Prediction App")

# Load trained model
try:
    with open("parcel.pkl", "rb") as f:
        model = pickle.load(f)
except FileNotFoundError:
    st.error("❌ Model file not found. Upload parcel_model.pkl to GitHub.")
    st.stop()

# User input
weight = st.number_input(
    "Enter parcel weight (kg)",
    min_value=0.0,
    step=0.1
)

# Predict button
if st.button("Predict Cost"):
    try:
        input_data = np.array([[weight]])
        prediction = model.predict(input_data)
        st.success(f"💰 Estimated Parcel Cost: ₹ {prediction[0]:.2f}")
    except NotFittedError:
        st.error("❌ Model is not trained. Please retrain and upload a fitted model.")
    except Exception as e:
        st.error(f"⚠️ Error: {e}")
