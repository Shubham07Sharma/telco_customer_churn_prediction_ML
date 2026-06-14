import streamlit as st
import pickle
import pandas as pd

# Load model & encoders
model_data = pickle.load(open("customer_churn_model.pkl", "rb"))
encoders = pickle.load(open("encoders.pkl", "rb"))

model = model_data["model"]
features = model_data["features_names"]

st.title("📊 Customer Churn Prediction")

input_dict = {}

# Create inputs dynamically
for feature in features:
    if feature in encoders:
        input_dict[feature] = st.selectbox(
            f"{feature}", list(encoders[feature].classes_)
        )
    else:
        input_dict[feature] = st.number_input(f"{feature}", value=0.0)

# Convert to dataframe
input_df = pd.DataFrame([input_dict])

# Apply encoding
for col in encoders:
    input_df[col] = encoders[col].transform(input_df[col])

# Arrange columns
input_df = input_df[features]

# Prediction
if st.button("Predict"):
    pred = model.predict(input_df)[0]

    if pred == 1:
        st.error("❌ Customer will churn")
    else:
        st.success("✅ Customer will stay")
        