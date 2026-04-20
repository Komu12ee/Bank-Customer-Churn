import pandas as pd
import numpy as np
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
X_train = joblib.load('processed_data/X_train.pkl')
X_test = joblib.load('processed_data/X_test.pkl')
y_train = joblib.load('processed_data/y_train.pkl')
y_test = joblib.load('processed_data/y_test.pkl')

# Define models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
}

results = []
trained_models = {}

os.makedirs('models', exist_ok=True)
os.makedirs('evaluation_plots', exist_ok=True)

for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    results.append({
        'Model': name,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1 Score': f1,
        'ROC-AUC': roc_auc
    })
    
    trained_models[name] = model
    # Save model
    joblib.dump(model, f'models/{name.replace(" ", "_").lower()}.pkl')
    
    # Confusion Matrix Plot
    plt.figure(figsize=(6, 4))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix: {name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(f'evaluation_plots/cm_{name.replace(" ", "_").lower()}.png')
    plt.close()

# Comparison Table
df_results = pd.DataFrame(results)
print("\n--- Model Comparison ---")
print(df_results.sort_values(by='ROC-AUC', ascending=False))

# Select Best Model
best_model_name = df_results.sort_values(by='ROC-AUC', ascending=False).iloc[0]['Model']
print(f"\nBest Model: {best_model_name}")

# Save the best model explicitly
best_model = trained_models[best_model_name]
joblib.dump(best_model, 'models/best_model.pkl')
joblib.dump(best_model_name, 'models/best_model_name.pkl')

print("\nModeling and Evaluation completed.")
