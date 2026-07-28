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

# ---------------- Linear Regression ----------------

if option == "Linear Regression":

    st.header("House Price Prediction")

    bedrooms = st.number_input("Bedrooms", min_value=0)
    bathrooms = st.number_input("Bathrooms", min_value=0.0)
    sqft_living = st.number_input("Sqft Living", min_value=0)
    sqft_lot = st.number_input("Sqft Lot", min_value=0)
    floors = st.number_input("Floors", min_value=0.0)
    waterfront = st.selectbox("Waterfront", [0, 1])
    view = st.number_input("View", min_value=0)
    condition = st.number_input("Condition", min_value=0)
    grade = st.number_input("Grade", min_value=0)
    sqft_above = st.number_input("Sqft Above", min_value=0)
    sqft_basement = st.number_input("Sqft Basement", min_value=0)
    yr_built = st.number_input("Year Built", min_value=1900)
    yr_renovated = st.number_input("Year Renovated", min_value=0)
    zipcode = st.number_input("Zipcode", min_value=0)
    lat = st.number_input("Latitude")
    long = st.number_input("Longitude")
    sqft_living15 = st.number_input("Sqft Living15", min_value=0)
    sqft_lot15 = st.number_input("Sqft Lot15", min_value=0)

    if st.button("Predict House Price"):

        input_data = [[
            bedrooms,
            bathrooms,
            sqft_living,
            sqft_lot,
            floors,
            waterfront,
            view,
            condition,
            grade,
            sqft_above,
            sqft_basement,
            yr_built,
            yr_renovated,
            zipcode,
            lat,
            long,
            sqft_living15,
            sqft_lot15
        ]]

        try:
             prediction = linear_model.predict(input_data)
             st.success("Predicted House Price = $" + str(round(prediction[0], 2)))
        except Exception as e:
             st.error(str(e))
# ---------------- Logistic Regression ----------------

if option == "Logistic Regression":

    st.header("Heart Disease Prediction (Logistic Regression)")

    age = st.number_input("Age", min_value=1, key="log_age")
    restingbp = st.number_input("Resting BP", min_value=50, key="log_bp")
    cholesterol = st.number_input("Cholesterol", min_value=50, key="log_chol")
    fastingbs = st.selectbox("Fasting Blood Sugar", [0, 1], key="log_fbs")
    maxhr = st.number_input("Max Heart Rate", min_value=50, key="log_hr")
    oldpeak = st.number_input("Oldpeak", value=0.0, key="log_old")

    sex_m = st.selectbox("Sex (Male=1, Female=0)", [0, 1], key="log_sex")
    cp = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"], key="log_cp")
    slope = st.selectbox("ST Slope", ["Flat", "Up", "Down"], key="log_slope")
    cp_ata = 1 if cp == "ATA" else 0
    cp_nap = 1 if cp == "NAP" else 0
    cp_ta = 1 if cp == "TA" else 0
    cp_asympt = 1 if cp == "ASY" else 0
    slope_flat = 1 if slope == "Flat" else 0
    slope_up = 1 if slope == "Up" else 0
    slope_down = 1 if slope == "Down" else 0
    ecg_normal = st.selectbox("Resting ECG Normal", [0, 1], key="log_ecg")
    ecg_st = st.selectbox("Resting ECG ST", [0, 1], key="log_ecgst")
    exercise = st.selectbox("Exercise Angina", [0, 1], key="log_ex")
    st.caption("Note: For Chest Pain select only 1 type as 1. Rest 3 as 0. Same for ST Slope.")   
    if st.button("Predict Disease"):
        input_data = [[
    age, restingbp, cholesterol, fastingbs,
    maxhr, oldpeak, sex_m,
    cp_ata, cp_nap, cp_ta, cp_asympt,  
    ecg_normal, ecg_st,
    exercise, slope_flat, slope_up, slope_down  
]]

        prediction = logistic_model.predict(input_data)

        if prediction[0] == 1:
            st.error("Heart Disease Detected")
        else:
            st.success("No Heart Disease")
# ---------------- KNN ----------------

if option == "KNN":

    st.header("Heart Disease Prediction (KNN)")

    age = st.number_input("Age", min_value=1, key="knn_age")
    restingbp = st.number_input("Resting BP", min_value=50, key="knn_bp")
    cholesterol = st.number_input("Cholesterol", min_value=50, key="knn_chol")
    fastingbs = st.selectbox("Fasting Blood Sugar", [0, 1], key="knn_fbs")
    maxhr = st.number_input("Max Heart Rate", min_value=50, key="knn_hr")
    oldpeak = st.number_input("Oldpeak", value=0.0, key="knn_old")

    sex_m = st.selectbox("Sex (Male=1, Female=0)", [0, 1], key="knn_sex")
    cp_ata = st.selectbox("Chest Pain ATA", [0, 1], key="knn_ata")
    cp_nap = st.selectbox("Chest Pain NAP", [0, 1], key="knn_nap")
    cp_ta = st.selectbox("Chest Pain TA", [0, 1], key="knn_ta")
    ecg_normal = st.selectbox("Resting ECG Normal", [0, 1], key="knn_ecg")
    ecg_st = st.selectbox("Resting ECG ST", [0, 1], key="knn_ecgst")
    exercise = st.selectbox("Exercise Angina", [0, 1], key="knn_ex")
    slope_flat = st.selectbox("ST Slope Flat", [0, 1], key="knn_flat")
    slope_up = st.selectbox("ST Slope Up", [0, 1], key="knn_up")

    if st.button("Predict using KNN"):

        input_data = [[
            age, restingbp, cholesterol, fastingbs,
            maxhr, oldpeak, sex_m,
            cp_ata, cp_nap, cp_ta,
            ecg_normal, ecg_st,
            exercise, slope_flat, slope_up
        ]]

        prediction = knn_model.predict(input_data)            
# ---------------- Naive Bayes ----------------

if option == "Naive Bayes":

    st.header("Heart Disease Prediction (Naive Bayes)")

    age = st.number_input("Age", min_value=1, key="nb_age")
    restingbp = st.number_input("Resting BP", min_value=50, key="nb_bp")
    cholesterol = st.number_input("Cholesterol", min_value=50, key="nb_chol")
    fastingbs = st.selectbox("Fasting Blood Sugar", [0, 1], key="nb_fbs")
    maxhr = st.number_input("Max Heart Rate", min_value=50, key="nb_hr")
    oldpeak = st.number_input("Oldpeak", value=0.0, key="nb_old")

    sex_m = st.selectbox("Sex (Male=1, Female=0)", [0, 1], key="nb_sex")
    cp_ata = st.selectbox("Chest Pain ATA", [0, 1], key="nb_ata")
    cp_nap = st.selectbox("Chest Pain NAP", [0, 1], key="nb_nap")
    cp_ta = st.selectbox("Chest Pain TA", [0, 1], key="nb_ta")
    ecg_normal = st.selectbox("Resting ECG Normal", [0, 1], key="nb_ecg")
    ecg_st = st.selectbox("Resting ECG ST", [0, 1], key="nb_ecgst")
    exercise = st.selectbox("Exercise Angina", [0, 1], key="nb_ex")
    slope_flat = st.selectbox("ST Slope Flat", [0, 1], key="nb_flat")
    slope_up = st.selectbox("ST Slope Up", [0, 1], key="nb_up")

    if st.button("Predict using Naive Bayes"):

        input_data = [[
            age, restingbp, cholesterol, fastingbs,
            maxhr, oldpeak, sex_m,
            cp_ata, cp_nap, cp_ta,
            ecg_normal, ecg_st,
            exercise, slope_flat, slope_up
        ]]

        prediction = naive_model.predict(input_data)

        if prediction[0] == 1:
            st.error("Heart Disease Detected")
        else:
            st.success("No Heart Disease")        
