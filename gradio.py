import gradio as gr
import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
import io
from PIL import Image
import traceback

# Load Models
def load_artifacts():
    model = joblib.load('models/best_model.pkl')
    scaler = joblib.load('processed_data/scaler.pkl')
    le = joblib.load('processed_data/label_encoder.pkl')
    explainer = joblib.load('models/shap_explainer.pkl')
    return model, scaler, le, explainer

model, scaler, le, explainer = load_artifacts()

def preprocess_input(credit_score, geography, gender, age, tenure, balance, num_products, has_card, is_active, salary):
    df = pd.DataFrame([{
        'CreditScore': credit_score,
        'Geography': geography,
        'Gender': gender,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_products,
        'HasCrCard': 1 if has_card == "Yes" else 0,
        'IsActiveMember': 1 if is_active == "Yes" else 0,
        'EstimatedSalary': salary
    }])
    
    # 1. Feature Engineering
    df['BalanceSalaryRatio'] = df['Balance'] / (df['EstimatedSalary'] + 1)
    df['TenureAgeRatio'] = df['Tenure'] / (df['Age'] + 1)
    df['ProductsPerYear'] = df['NumOfProducts'] / (df['Tenure'] + 1)
    df['EngagementScore'] = df['IsActiveMember'] * df['NumOfProducts']
    
    # 2. Categorical Encoding
    df['Geography_Germany'] = 1 if df['Geography'].iloc[0] == 'Germany' else 0
    df['Geography_Spain'] = 1 if df['Geography'].iloc[0] == 'Spain' else 0
    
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

def predict_churn(credit_score, geography, gender, age, tenure, balance, num_products, has_card, is_active, salary):
    try:
        processed_input = preprocess_input(credit_score, geography, gender, age, tenure, balance, num_products, has_card, is_active, salary)
        
        # Prediction
        prediction_prob = model.predict_proba(processed_input)[:, 1][0]
        prediction = 1 if prediction_prob > 0.5 else 0
        
        if prediction_prob > 0.7:
            risk_label = "High Risk 🔴"
        elif prediction_prob > 0.4:
            risk_label = "Medium Risk 🟠"
        else:
            risk_label = "Low Risk 🟢"
            
        result_text = f"**Churn Probability:** {prediction_prob:.2%}\n\n**Risk Level:** {risk_label}\n\n"
        if prediction == 1:
            result_text += "⚠️ **Alert:** The customer is likely to leave."
        else:
            result_text += "✅ **Safe:** The customer is likely to stay."

        # SHAP Plot
        shap_vals = explainer.shap_values(processed_input)
        if isinstance(shap_vals, list):
            if len(shap_vals) > 1: shap_vals = shap_vals[1]
            else: shap_vals = shap_vals[0]
            
        fig, ax = plt.subplots(figsize=(8, 6))
        features = processed_input.columns
        vals = shap_vals[0]
        
        indices = np.argsort(np.abs(vals))[-10:] # Top 10
        plt.barh(range(len(indices)), vals[indices], align='center', color=['red' if v > 0 else 'blue' for v in vals[indices]])
        plt.yticks(range(len(indices)), [features[i] for i in indices])
        plt.title("Key Factors Influencing Prediction")
        plt.xlabel("SHAP Value (Positive = Incr. Churn Risk)")
        plt.tight_layout()
        
        # Save to in-memory buffer to bypass all file system permission issues
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf)
        
        return result_text, img
    except Exception as e:
        error_trace = traceback.format_exc()
        return f"### ⚠️ Server Error During Prediction\n```python\n{error_trace}\n```", None

with gr.Blocks(title="Bank Customer Churn Prediction") as demo:
    gr.Markdown("# 🏦 Bank Customer Churn Prediction & Risk Scoring")
    gr.Markdown("Predict whether a customer is likely to leave the bank and assign a risk score. It explains the key factors driving the churn prediction using **SHAP** values.")
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Customer Information")
            credit_score = gr.Slider(300, 850, value=600, label="Credit Score")
            geography = gr.Dropdown(["France", "Germany", "Spain"], value="France", label="Geography")
            gender = gr.Dropdown(["Male", "Female"], value="Male", label="Gender")
            age = gr.Slider(18, 100, value=35, label="Age")
            tenure = gr.Slider(0, 10, value=5, label="Tenure (Years)")
            balance = gr.Number(value=0.0, label="Balance ($)")
            num_products = gr.Slider(1, 4, value=1, step=1, label="Number of Products")
            has_card = gr.Dropdown(["Yes", "No"], value="Yes", label="Has Credit Card?")
            is_active = gr.Dropdown(["Yes", "No"], value="Yes", label="Is Active Member?")
            salary = gr.Number(value=50000.0, label="Estimated Salary ($)")
            
            predict_btn = gr.Button("Predict Churn / Risk Score", variant="primary")
            
        with gr.Column():
            gr.Markdown("### Prediction Results")
            result_output = gr.Markdown()
            plot_output = gr.Image(label="SHAP Feature Importance", type="pil", interactive=False)

    gr.Markdown("---")
    gr.Markdown("### Historical Context")
    gr.Markdown("*ℹ️ Based on our latest model evaluation, Age, Number of Products, and Geography are the top drivers of churn.*")
    
    with gr.Accordion("Show Model Evaluation Summary", open=False):
        with gr.Row():
            gr.Image(value="plots/correlation_heatmap.png", label="Feature Correlations", interactive=False)
            gr.Image(value="plots/shap_summary.png", label="Global Feature Importance (SHAP)", interactive=False)

    predict_btn.click(
        fn=predict_churn,
        inputs=[credit_score, geography, gender, age, tenure, balance, num_products, has_card, is_active, salary],
        outputs=[result_output, plot_output]
    )

if __name__ == "__main__":
    demo.launch()
