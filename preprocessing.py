import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
import joblib
import os

# Load data
df = pd.read_csv('European_Bank.csv')

# 1. Drop unnecessary columns
# Year is constant (2025), CustomerId and Surname are identifiers
cols_to_drop = ['Year', 'CustomerId', 'Surname']
df = df.drop(columns=cols_to_drop)

# 2. Feature Engineering
# BalanceSalaryRatio = Balance / EstimatedSalary
df['BalanceSalaryRatio'] = df['Balance'] / (df['EstimatedSalary'] + 1) # Add 1 to avoid division by zero

# TenureAgeRatio = Tenure / Age
df['TenureAgeRatio'] = df['Tenure'] / (df['Age'] + 1)

# ProductsPerYear = NumOfProducts / (Tenure+1)
df['ProductsPerYear'] = df['NumOfProducts'] / (df['Tenure'] + 1)

# EngagementScore = IsActiveMember * NumOfProducts
df['EngagementScore'] = df['IsActiveMember'] * df['NumOfProducts']

# 3. Categorical Encoding
# Geography -> One-hot
df = pd.get_dummies(df, columns=['Geography'], drop_first=True)

# Gender -> Label encoding (or one-hot, but binary is fine with label)
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])

# 4. Splitting Data
X = df.drop('Exited', axis=1)
y = df['Exited']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 5. Scaling Numerical Features
# We should scale BEFORE SMOTE to ensure SMOTE works on a normalized space
scaler = StandardScaler()
numerical_cols = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary', 
                  'BalanceSalaryRatio', 'TenureAgeRatio', 'ProductsPerYear', 'EngagementScore']

X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

# 6. Handling Imbalance (SMOTE)
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

# Save processed data and objects
os.makedirs('processed_data', exist_ok=True)
joblib.dump(X_train_res, 'processed_data/X_train.pkl')
joblib.dump(X_test, 'processed_data/X_test.pkl')
joblib.dump(y_train_res, 'processed_data/y_train.pkl')
joblib.dump(y_test, 'processed_data/y_test.pkl')
joblib.dump(scaler, 'processed_data/scaler.pkl')
joblib.dump(le, 'processed_data/label_encoder.pkl')

print("Preprocessing and Feature Engineering completed.")
print(f"Original training set shape: {X_train.shape}")
print(f"Resampled training set shape: {X_train_res.shape}")
print(f"Features: {X_train_res.columns.tolist()}")
