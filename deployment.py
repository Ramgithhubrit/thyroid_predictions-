import streamlit as st
import pandas as pd
import pickle
import base64

# Set background image
def set_bg(img_path):
    with open(img_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    st.markdown(f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-attachment: fixed;
        }}
        </style>
    """, unsafe_allow_html=True)

# Set your background image file
set_bg("thyroid_pic.jpg")  # Make sure this image is in the same folder

# Load trained model
with open("thyroid_model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("🧬 Thyroid Cancer Predictor")
st.markdown("Enter patient information to predict cancer recurrence.")

# Input fields
age = st.number_input("Age", 1, 120)
gender = st.selectbox("Gender", ["Male", "Female"])
smoking = st.selectbox("Smoking", ["Yes", "No"])
hx_smoking = st.selectbox("Hx Smoking", ["Yes", "No"])
hx_radiotherapy = st.selectbox("Hx Radiotherapy", ["Yes", "No"])
thyroid_fn = st.selectbox("Thyroid Function", ["Normal", "Abnormal"])
physical_exam = st.selectbox("Physical Examination", ["Palpable", "Non-Palpable"])
adenopathy = st.selectbox("Adenopathy", ["Yes", "No"])
pathology = st.selectbox("Pathology", ["PTC", "FTC", "MTC", "ATC"])
focality = st.selectbox("Focality", ["Unifocal", "Multifocal"])
risk = st.selectbox("Risk", ["Low", "Intermediate", "High"])
t = st.selectbox("T", ["T1", "T2", "T3", "T4"])
n = st.selectbox("N", ["N0", "N1", "N2"])
m = st.selectbox("M", ["M0", "M1"])
stage = st.selectbox("Stage", ["I", "II", "III", "IV"])
response = st.selectbox("Response", ["Complete", "Incomplete"])

# Convert to model input format using one-hot encoding
input_dict = {
    "Age": age,
    "Gender_" + gender: 1,
    "Smoking_" + smoking: 1,
    "Hx Smoking_" + hx_smoking: 1,
    "Hx Radiothreapy_" + hx_radiotherapy: 1,
    "Thyroid Function_" + thyroid_fn: 1,
    "Physical Examination_" + physical_exam: 1,
    "Adenopathy_" + adenopathy: 1,
    "Pathology_" + pathology: 1,
    "Focality_" + focality: 1,
    "Risk_" + risk: 1,
    "T_" + t: 1,
    "N_" + n: 1,
    "M_" + m: 1,
    "Stage_" + stage: 1,
    "Response_" + response: 1
}

# Fill missing dummy columns with 0
model_features = model.feature_names_in_  # use model input feature list
input_data = pd.DataFrame([{col: input_dict.get(col, 0) for col in model_features}])

# Prediction
if st.button("Predict"):
    result = model.predict(input_data)[0]
    st.success("🔬 Recurrence Likely" if result == 1 else "✅ No Recurrence Detected")