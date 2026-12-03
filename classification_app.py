import joblib
import pandas as pd 
import streamlit as st


st.set_page_config(page_title="Diabetes Risk Predictor")
model = joblib.load("classification_model.joblib")

st.title("Diabetes Risk Predictor")
st.write("Enter the required patient measurements, then click on Predict.")
st.info("This is for educational purposes only, not a medical diagnosis.")

col1, col2 = st.columns(2)
with col1:
    Pregnancies = st.number_input("Pregnancies", 0, 20, 1)
    Glucose = st.number_input("Glucose (mg/dL)", 40, 300, 120)
    Bloodpressure = st.number_input("Blood Pressure (mm Hg)", 20, 140, 70)
    Skinthickness = st.number_input("Skin Thickness (mm)", 5, 100, 20)

with col2:
    Insulin = st.number_input("Insulin (mu U/ml)", 10, 900, 80)
    BMI = st.number_input("BMI", 10.0, 70.0, 30.0, step=0.1)
    Dpf = st.number_input("Diabetes Pedigree Function", 0.05, 2.5, 0.5, step=0.01)
    Age = st.number_input("Age (years)", 18, 100, 35)

if st.button("Predict"):
    input_map = {
        "pregnancies": Pregnancies,
        "glucose": Glucose,
        "bloodpressure": Bloodpressure,
        "skinthickness": Skinthickness,
        "insulin": Insulin,
        "bmi": BMI,
        "diabetespedigreefunction": Dpf,
        "age": Age,
    }

    if hasattr(model, "feature_names_in_"):
        row_data = {
            col: input_map.get(col.strip().lower(), 0)
            for col in model.feature_names_in_
        }
        row = pd.DataFrame([row_data])
    else:
        row = pd.DataFrame(
            [[Pregnancies, Glucose, Bloodpressure, Skinthickness, Insulin, BMI, Dpf, Age]],
            columns=[
                "Pregnancies",
                "Glucose",
                "BloodPressure",
                "SkinThickness",
                "Insulin",
                "BMI",
                "DiabetesPedigreeFunction",
                "Age",
            ],
        )

    prob = model.predict_proba(row)[0][1]

    if prob >= 0.5:
        st.error(f"Higher risk of diabetes\n\nThe probability of diabetes is {prob:.1%}")
    else:
        st.success(f"Lower risk of diabetes\n\nThe probability of diabetes is {prob:.1%}")


