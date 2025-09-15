import streamlit as st
import pandas as pd
import pickle

# Load your trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Manually specify the feature names your model expects
feature_list = ['id', 'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean', 'compactness_mean', 'concavity_mean', 'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean', 'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se', 'compactness_se', 'concavity_se', 'concave points_se', 'symmetry_se', 'fractal_dimension_se', 'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst', 'smoothness_worst', 'compactness_worst', 'concavity_worst', 'concave points_worst', 'symmetry_worst', 'fractal_dimension_worst'
]  # Replace with your actual features

st.title("ML Model Prediction App")

# Input fields for each feature
input_data = {}
for feature in feature_list:
    input_data[feature] = st.text_input(f"Enter value for {feature}")

# Convert input to DataFrame
input_df = pd.DataFrame([input_data])

# Convert numeric columns to proper type
for feature in feature_list:
    try:
        input_df[feature] = pd.to_numeric(input_df[feature])
    except ValueError:
        st.error(f"Invalid input for {feature}. Please enter a number.")
        st.stop()

# Make prediction
if st.button("Predict"):
    prediction = model.predict(input_df)
    st.success(f"Predicted value: {prediction[0]}")
