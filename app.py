import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="Session 23 AIML Models")
st.title("Session 23 AIML Models")

option = st.sidebar.selectbox(
    "Select Model",
    ["Linear Regression", "Logistic Regression", "KNN", "Naive Bayes"]
)

linear_model = joblib.load("linear_model.pkl")
logistic_model = joblib.load("logistic_model.pkl")
knn_model = joblib.load("knn_model.pkl")
naive_model = joblib.load("naive_bayes_model.pkl")

if option == "Linear Regression":
    st.header("House Price Prediction")
    bedrooms = st.number_input("Bedrooms", 0, 10, 3)
    bathrooms = st.number_input("Bathrooms", 0.0, 8.0, 2.0)
    sqft_living = st.number_input("Sqft Living", 500, 10000, 1800)
    sqft_lot = st.number_input("Sqft Lot", 1000, 100000, 5000)
    floors = st.number_input("Floors", 1.0, 3.5, 1.0)
    waterfront = st.selectbox("Waterfront", [0, 1])
    view = st.number_input("View", 0, 4, 0)
    condition = st.number_input("Condition", 1, 5, 3)
    grade = st.number_input("Grade", 3, 13, 7)
    sqft_above = st.number_input("Sqft Above", 500, 10000, 1800)
    sqft_basement = st.number_input("Sqft Basement", 0, 3000, 0)
    yr_built = st.number_input("Year Built", 1900, 2025, 1990)
    yr_renovated = st.number_input("Year Renovated", 0, 2025, 0)
    zipcode = st.number_input("Zipcode", 98001, 98199, 98103)
    lat = st.number_input("Latitude", 47.1, 47.8, 47.5)
    long = st.number_input("Longitude", -122.5, -121.2, -122.2)
    sqft_living15 = st.number_input("Sqft Living15", 500, 10000, 1800)
    sqft_lot15 = st.number_input("Sqft Lot15", 1000, 100000, 5000)

    if st.button("Predict House Price"):
        input_data = pd.DataFrame([[bedrooms, bathrooms, sqft_living, sqft_lot, floors, waterfront,
                       view, condition, grade, sqft_above, sqft_basement, yr_built,
                       yr_renovated, zipcode, lat, long, sqft_living15, sqft_lot15]],
                       columns=['bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors', 'waterfront',
                       'view', 'condition', 'grade', 'sqft_above', 'sqft_basement', 'yr_built',
                       'yr_renovated', 'zipcode', 'lat', 'long', 'sqft_living15', 'sqft_lot15'])
        prediction = linear_model.predict(input_data)
        st.success(f"Predicted House Price = ${round(prediction[0], 2)}")

else:
    st.header(f"Heart Disease - {option}")
    if option == "Logistic Regression": model = logistic_model
    elif option == "KNN": model = knn_model
    else: model = naive_model

    age = st.number_input("Age", 18, 100, 54)
    restingbp = st.number_input("RestingBP", 80, 200, 130)
    cholesterol = st.number_input("Cholesterol", 100, 600, 250)
    fastingbs = st.selectbox("FastingBS > 120", [0,1])
    maxhr = st.number_input("MaxHR", 60, 220, 150)
    oldpeak = st.number_input("Oldpeak", 0.0, 6.0, 1.5)
    sex = st.selectbox("Sex", ["M", "F"])
    cp = st.selectbox("ChestPainType", ["ATA", "NAP", "TA", "ASY"])
    ecg = st.selectbox("RestingECG", ["Normal", "ST", "LVH"])
    exercise = st.selectbox("ExerciseAngina", ["N", "Y"])
    slope = st.selectbox("ST_Slope", ["Up", "Flat", "Down"])

    if st.button("Predict Disease"):
        sex_M = 1 if sex == "M" else 0
        cp_ATA = 1 if cp == "ATA" else 0
        cp_NAP = 1 if cp == "NAP" else 0
        cp_TA = 1 if cp == "TA" else 0
        cp_ASY = 1 if cp == "ASY" else 0
        ecg_Normal = 1 if ecg == "Normal" else 0
        ecg_ST = 1 if ecg == "ST" else 0
        ecg_LVH = 1 if ecg == "LVH" else 0
        exercise_Y = 1 if exercise == "Y" else 0
        slope_Up = 1 if slope == "Up" else 0
        slope_Flat = 1 if slope == "Flat" else 0
        slope_Down = 1 if slope == "Down" else 0

        input_data = pd.DataFrame([[age, restingbp, cholesterol, fastingbs, maxhr, oldpeak, sex_M,
                       cp_ATA, cp_NAP, cp_TA, cp_ASY,
                       ecg_Normal, ecg_ST, ecg_LVH, exercise_Y, slope_Flat, slope_Up, slope_Down]],
                       columns=['Age','RestingBP','Cholesterol','FastingBS','MaxHR','Oldpeak','Sex_M',
                       'ChestPainType_ATA','ChestPainType_NAP','ChestPainType_TA','ChestPainType_ASY',
                       'RestingECG_Normal','RestingECG_ST','RestingECG_LVH','ExerciseAngina_Y',
                       'ST_Slope_Flat','ST_Slope_Up','ST_Slope_Down'])
        
        pred = model.predict(input_data)[0]
        st.success("Result: No Disease" if pred==0 else "Result: Disease Detected")
