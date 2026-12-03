import joblib
import pandas as pd 
import streamlit as st


st.set_page_config(page_title="Diabetes Risk Predictor")
model=joblib.load("classification_model.joblib")
st.title("diabetese risk predictor")
st.write("enter the required patient measurement,then click on predict")
st.info("This is for only educational purpose , not a medical diagonosis ")

col1, col2=st.columns(2)
with col1:
    Pregnancies=st.number_input("pregnancies",0,20,1)
    Glucose=st.number_input("Glucose (mg/dl)",40,300,120)
    Bloodpressure=st.number_input("Bloodpressure (mm hg)",20,140,70)
    Skinthickness= st.number_input("skinthickness(mm)",5,100,20)
with col2:
    Insulin=st.number_input("Insulin (mu U/ml)",10,900,80)
    BMI=st.number_input("BMI",10.0,70.0,30.0 , step=0.1)
    Dpf=st.number_input("DiabetesePedigreeFunction", 0.05, 2.5, 0.5, step=0.01)
    Age=st.number_input("Age (years)",18,100,35)

if st.button("Predict"):
    row=pd.DataFrame([{"Pregnancies": Pregnancies, "Glucose": Glucose,
        "BloodPressure": Bloodpressure, "SkinThickness": Skinthickness,
        "Insulin": Insulin, "BMI": BMI,
        "DiabetesPedigreeFunction":Dpf, "Age": Age
    }])
    prob=model.predict_proba(row)[0][1]
    if prob >=0.5:
        st.error(f"Higher risk of diabetese\n the probability of diabetes is{prob:.1%})")
    else:
        st.success(f"Lower risk of diabetes \n the probability of diabetese is {prob:.1%}")

