import streamlit as st
import requests

st.set_page_config(page_title="Healthcare AI Suite", page_icon="🏥")
st.title("🏥 Healthcare AI Suite")
st.write("Predict risks of Heart Disease and Diabetes using AI models. Enter patient details below:")

disease = st.selectbox("Select Prediction Model", ["Heart Disease", "Diabetes"])

# Heart Disease Prediction Form
if disease == "Heart Disease":
    st.header("Heart Disease Prediction")
    age = st.number_input("Age", 18, 100, 40)
    sex = st.radio("Sex", [("Female", 0), ("Male", 1)], format_func=lambda x: x[0])[1]
    cp = st.selectbox("Chest Pain Type (0-3)", list(range(4)))
    trestbps = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
    chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)
    fbs = st.radio("Fasting Blood Sugar > 120 mg/dl", [("No", 0), ("Yes", 1)], format_func=lambda x: x[0])[1]
    restecg = st.selectbox("Resting ECG Results (0-2)", [0, 1, 2])
    thalach = st.number_input("Max Heart Rate Achieved", 60, 220, 150)
    exang = st.radio("Exercise Induced Angina", [("No", 0), ("Yes", 1)], format_func=lambda x: x)[1]
    oldpeak = st.number_input("Oldpeak (ST depression)", 0.0, 10.0, 1.0)
    slope = st.selectbox("Slope of the peak exercise ST segment (0-2)", [0, 1, 2])
    ca = st.selectbox("Number of major vessels colored by fluoroscopy (0-3)", [0, 1, 2, 3])
    thal = st.selectbox("Thalassemia (1=normal; 2=fixed defect; 3=reversible defect)", [1, 2, 3])

    user_data = [
        age, sex, cp, trestbps, chol, fbs, restecg,
        thalach, exang, oldpeak, slope, ca, thal
    ]

    if st.button("Predict Heart Disease"):
        with st.spinner("Fetching prediction..."):
            try:
                res = requests.post(
                    "http://localhost:5000/predict/heart",
                    json={"data": user_data},
                    timeout=10
                )
                conf = res.json()['confidence'] * 100
                st.success(f"Predicted heart disease risk: {conf:.2f}%")
            except Exception as e:
                st.error(f"Prediction failed: {e}")

# Diabetes Prediction Form
if disease == "Diabetes" :
    st.header("Diabetes Prediction")
    preg = st.number_input("Pregnancies", 0, 20, 1)
    glucose = st.number_input("Glucose", 50, 200, 100)
    bp = st.number_input("Blood Pressure", 30, 140, 70)
    skin = st.number_input("Skin Thickness", 7, 99, 20)
    insulin = st.number_input("Insulin", 0, 846, 79)
    bmi = st.number_input("BMI", 10.0, 70.0, 25.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
    age = st.number_input("Age", 10, 100, 30)

    user_data = [preg, glucose, bp, skin, insulin, bmi, dpf, age]

    if st.button("Predict Diabetes"):
        with st.spinner("Fetching prediction..."):
            try:
                res = requests.post(
                    "http://localhost:5000/predict/diabetes",
                    json={"data": user_data},
                    timeout=10
                )
                conf = res.json()['confidence'] * 100
                st.success(f"Predicted diabetes risk: {conf:.2f}%")
            except Exception as e:
                st.error(f"Prediction failed: {e}")
