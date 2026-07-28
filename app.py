import streamlit as st
import joblib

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
        input_data = [[bedrooms, bathrooms, sqft_living, sqft_lot, floors, waterfront,
                       view, condition, grade, sqft_above, sqft_basement, yr_built,
                       yr_renovated, zipcode, lat, long, sqft_living15, sqft_lot15]]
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
        sex_m = 1 if sex == "M" else 0
        cp_ata, cp_nap, cp_ta, cp_asympt = [1 if cp==x else 0 for x in ["ATA","NAP","TA","ASY"]]
        ecg_normal, ecg_st = [1 if ecg==x else 0 for x in ["Normal","ST"]]
        exercise = 1 if exercise == "Y" else 0
        slope_up, slope_flat, slope_down = [1 if slope==x else 0 for x in ["Up","Flat","Down"]]
        input_data = [[age, restingbp, cholesterol, fastingbs, maxhr, oldpeak, sex_m,
                       cp_ata, cp_nap, cp_ta, cp_asympt,
                       ecg_normal, ecg_st, exercise, slope_flat, slope_up, slope_down]]
        pred = model.predict(input_data)[0]
        st.success("Result: No Disease" if pred==0 else "Result: Disease Detected")
