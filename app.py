import streamlit as st
import pandas as pd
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

    bedrooms = st.number_input("Bedrooms", min_value=1, value=3)
    bathrooms = st.number_input("Bathrooms", min_value=1.0, value=2.0)
    sqft_living = st.number_input("Sqft Living", min_value=100, value=1500)

    if st.button("Predict Price"):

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

    prediction = linear_model.predict(input_data)

    st.success("Predicted House Price = $" + str(round(prediction[0], 2)))
if option == "Logistic Regression":
    st.header("Heart Disease Prediction (Logistic Regression)")

    age = st.number_input("Age", min_value=1, value=50)
    restingbp = st.number_input("Resting BP", min_value=50, value=120)
    cholesterol = st.number_input("Cholesterol", min_value=50, value=200)
    maxhr = st.number_input("Max Heart Rate", min_value=50, value=150)

    if st.button("Predict Disease"):

    input_data = [[
        age,
        restingbp,
        cholesterol,
        0,
        maxhr,
        0.0,
        1,
        1,0,0,
        1,0,
        0,
        0,1
    ]]

    prediction = logistic_model.predict(input_data)

    if prediction[0] == 1:
        st.error("Heart Disease Detected")
    else:
        st.success("No Heart Disease")
    
if option == "KNN":
    st.header("Heart Disease Prediction (KNN)")

    age = st.number_input("Age", min_value=1, value=50, key="knn_age")
    restingbp = st.number_input("Resting BP", min_value=50, value=120, key="knn_bp")
    cholesterol = st.number_input("Cholesterol", min_value=50, value=200, key="knn_chol")
    maxhr = st.number_input("Max Heart Rate", min_value=50, value=150, key="knn_hr")
if st.button("Predict using KNN"):

    input_data = [[
        age,
        restingbp,
        cholesterol,
        0,
        maxhr,
        0.0,
        1,
        1,0,0,
        1,0,
        0,
        0,1
    ]]

    prediction = knn_model.predict(input_data)

    if prediction[0] == 1:
        st.error("Heart Disease Detected")
    else:
        st.success("No Heart Disease")
    
if option == "Naive Bayes":
    st.header("Heart Disease Prediction (Naive Bayes)")

    age = st.number_input("Age", min_value=1, value=50, key="nb_age")
    restingbp = st.number_input("Resting BP", min_value=50, value=120, key="nb_bp")
    cholesterol = st.number_input("Cholesterol", min_value=50, value=200, key="nb_chol")
    maxhr = st.number_input("Max Heart Rate", min_value=50, value=150, key="nb_hr")
if st.button("Predict using Naive Bayes"):

    input_data = [[
        age,
        restingbp,
        cholesterol,
        0,
        maxhr,
        0.0,
        1,
        1,0,0,
        1,0,
        0,
        0,1
    ]]

    prediction = naive_model.predict(input_data)

    if prediction[0] == 1:
        st.error("Heart Disease Detected")
    else:
        st.success("No Heart Disease")
    
