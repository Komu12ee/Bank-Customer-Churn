import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os

# Load data and model
X_test = joblib.load('processed_data/X_test.pkl')
best_model = joblib.load('models/best_model.pkl')
best_model_name = joblib.load('models/best_model_name.pkl')

print(f"Generating SHAP values for {best_model_name}...")

# Create explainer
# For tree-based models (RF, GBM, XGB), use TreeExplainer
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_test)

# Handle different output formats of shap_values (some return a list for binary classes)
if isinstance(shap_values, list):
    # For binary classification, typically index 1 is the positive class
    # but some models might return index 0 as the only class if it's 1D
    if len(shap_values) > 1:
        shap_values_to_plot = shap_values[1]
    else:
        shap_values_to_plot = shap_values[0]
else:
    shap_values_to_plot = shap_values

# Save SHAP Summary Plot
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values_to_plot, X_test, show=False)
os.makedirs('plots', exist_ok=True)
plt.savefig('plots/shap_summary.png', bbox_inches='tight')
plt.close()

# Risk Scoring Logic
def get_risk_score(probability):
    if probability > 0.7:
        return 'High Risk'
    elif 0.4 <= probability <= 0.7:
        return 'Medium Risk'
    else:
        return 'Low Risk'

# Calculate risk scores for test set
y_prob = best_model.predict_proba(X_test)[:, 1]
risk_scores = [get_risk_score(p) for p in y_prob]

# Combine with X_test for analysis
X_test_with_risk = X_test.copy()
X_test_with_risk['Churn_Probability'] = y_prob
X_test_with_risk['Risk_Level'] = risk_scores

print("\n--- Risk Distribution in Test Set ---")
print(X_test_with_risk['Risk_Level'].value_counts())

# Save results
os.makedirs('results', exist_ok=True)
X_test_with_risk.to_csv('results/test_predictions_with_risk.csv', index=False)
joblib.dump(explainer, 'models/shap_explainer.pkl')

print("\nExplainability and Risk Scoring completed.")
