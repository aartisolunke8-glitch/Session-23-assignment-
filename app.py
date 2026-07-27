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

    if st.button("Predict House Price"):
        st.warning("Frontend created. Connect all input features for complete prediction.")
