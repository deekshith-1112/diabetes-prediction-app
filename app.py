import streamlit as st
import numpy as np
import joblib
import os
import subprocess
import base64

MODEL_PATH = "model.pkl"
SCALER_PATH = "scaler.pkl"

@st.cache_resource
def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        subprocess.run(["python", "train_model.py"], check=True)
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

# Function to set background image using Base64
def set_bg_image(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        /* Make all main text white */
        .css-18e3th9 {{
            color: white;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

def main():
    st.set_page_config(page_title="Diabetes Prediction App 🩺", layout="wide")

    # Set the background image (make sure 'background.jpg' is in the same folder)
    set_bg_image("background.jpg")

    # App title and description directly on the background
    st.title("Diabetes Prediction App 🩺")
    st.write("Enter patient details below to predict diabetes.")

    # Input fields
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
    glucose = st.number_input("Glucose", min_value=0, max_value=300, value=120)
    blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
    skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
    insulin = st.number_input("Insulin", min_value=0, max_value=900, value=80)
    bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=2.5, value=0.5)
    age = st.number_input("Age", min_value=1, max_value=120, value=30)

    # Prepare input for prediction
    input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]])
    model, scaler = load_artifacts()
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    # Prediction button
    if st.button("Predict"):
        if prediction == 1:
            st.error(f"The patient is likely Diabetic (Probability: {probability:.2f})")
        else:
            st.success(f"The patient is likely Non-Diabetic (Probability: {probability:.2f})")

if __name__ == "__main__":
    main()
