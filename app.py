import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import shap

# Set Page Config
st.set_page_config(page_title="Churn Prediction & Risk Scoring", layout="wide")

# Title and Description
st.title("🏦 Bank Customer Churn Prediction & Risk Scoring")
st.markdown("""
This app predicts whether a customer is likely to leave the bank and assigns a risk score.
It also explains the key factors driving the churn prediction using **SHAP** values.
""")

# Load Models and Artifacts
@st.cache_resource
def load_artifacts():
    model = joblib.load('models/best_model.pkl')
    scaler = joblib.load('processed_data/scaler.pkl')
    le = joblib.load('processed_data/label_encoder.pkl')
    explainer = joblib.load('models/shap_explainer.pkl')
    return model, scaler, le, explainer

try:
    model, scaler, le, explainer = load_artifacts()
except Exception as e:
    st.error(f"Error loading models: {e}. Please ensure you've run the training scripts first.")
    st.stop()

# Sidebar Inputs
st.sidebar.header("Customer Information")

def user_input_features():
    credit_score = st.sidebar.slider("Credit Score", 300, 850, 600)
    geography = st.sidebar.selectbox("Geography", ["France", "Germany", "Spain"])
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    age = st.sidebar.slider("Age", 18, 100, 35)
    tenure = st.sidebar.slider("Tenure (Years)", 0, 10, 5)
    balance = st.sidebar.number_input("Balance ($)", value=0.0, step=1000.0)
    num_products = st.sidebar.slider("Number of Products", 1, 4, 1)
    has_card = st.sidebar.selectbox("Has Credit Card?", [1, 0])
    is_active = st.sidebar.selectbox("Is Active Member?", [1, 0])
    salary = st.sidebar.number_input("Estimated Salary ($)", value=50000.0, step=5000.0)
    
    data = {
        'CreditScore': credit_score,
        'Geography': geography,
        'Gender': gender,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_products,
        'HasCrCard': has_card,
        'IsActiveMember': is_active,
        'EstimatedSalary': salary
    }
    return pd.DataFrame([data])

input_df = user_input_features()

# Display Input Features
st.subheader("Customer Details")
st.write(input_df)

# Preprocessing
def preprocess_input(df, scaler, le):
    # 1. Feature Engineering
    df['BalanceSalaryRatio'] = df['Balance'] / (df['EstimatedSalary'] + 1)
    df['TenureAgeRatio'] = df['Tenure'] / (df['Age'] + 1)
    df['ProductsPerYear'] = df['NumOfProducts'] / (df['Tenure'] + 1)
    df['EngagementScore'] = df['IsActiveMember'] * df['NumOfProducts']
    
    # 2. Categorical Encoding
    # Handle Geography (One-hot)
    df['Geography_Germany'] = 1 if df['Geography'].iloc[0] == 'Germany' else 0
    df['Geography_Spain'] = 1 if df['Geography'].iloc[0] == 'Spain' else 0
    
    # Handle Gender (Label)
    df['Gender'] = le.transform(df['Gender'])
    
    # 3. Drop strings
    final_df = df.drop(columns=['Geography'])
    
    # Ensure column order matches training
    cols = ['CreditScore', 'Gender', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary', 'BalanceSalaryRatio', 'TenureAgeRatio', 'ProductsPerYear', 'EngagementScore', 'Geography_Germany', 'Geography_Spain']
    final_df = final_df[cols]
    
    # 4. Scaling
    num_cols = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary', 'BalanceSalaryRatio', 'TenureAgeRatio', 'ProductsPerYear', 'EngagementScore']
    final_df[num_cols] = scaler.transform(final_df[num_cols])
    
    return final_df

processed_input = preprocess_input(input_df.copy(), scaler, le)

# Prediction
prediction_prob = model.predict_proba(processed_input)[:, 1][0]
prediction = 1 if prediction_prob > 0.5 else 0

# Risk Score logic
def get_risk(prob):
    if prob > 0.7: return "High Risk", "red"
    elif prob > 0.4: return "Medium Risk", "orange"
    else: return "Low Risk", "green"

risk_label, risk_color = get_risk(prediction_prob)

# Results Column
col1, col2 = st.columns(2)

with col1:
    st.subheader("Prediction")
    if prediction == 1:
        st.error("CHURN: The customer is likely to leave.")
    else:
        st.success("RETAIN: The customer is likely to stay.")
    
    st.metric("Churn Probability", f"{prediction_prob:.2%}")
    st.markdown(f"Risk Level: <span style='color:{risk_color}; font-weight:bold;'>{risk_label}</span>", unsafe_allow_html=True)

with col2:
    st.subheader("Explainability (SHAP)")
    # SHAP Values for this instance
    shap_vals = explainer.shap_values(processed_input)
    
    # Handle output format
    if isinstance(shap_vals, list):
        if len(shap_vals) > 1: shap_vals = shap_vals[1]
        else: shap_vals = shap_vals[0]
    
    # SHAP Bar Chart
    fig, ax = plt.subplots(figsize=(8, 6))
    features = processed_input.columns
    vals = shap_vals[0]
    
    # Sort features by importance
    indices = np.argsort(np.abs(vals))[-10:] # Top 10
    plt.barh(range(len(indices)), vals[indices], align='center', color=['red' if v > 0 else 'blue' for v in vals[indices]])
    plt.yticks(range(len(indices)), [features[i] for i in indices])
    plt.title("Key Factors Influencing Prediction")
    plt.xlabel("SHAP Value (Positive = Incr. Churn Risk)")
    st.pyplot(fig)

# Global Insights (Optional)
st.divider()
st.subheader("Historical Context")
st.info("Based on our latest model evaluation, Age, Number of Products, and Geography are the top drivers of churn.")

if st.checkbox("Show Model Evaluation Summary"):
    st.image("plots/correlation_heatmap.png", caption="Feature Correlations")
    st.image("plots/shap_summary.png", caption="Global Feature Importance (SHAP)")
