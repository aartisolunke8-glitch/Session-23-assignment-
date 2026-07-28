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

        prediction = linear_model.predict(input_data)

        st.success("Predicted House Price = $" + str(round(prediction[0], 2)))
