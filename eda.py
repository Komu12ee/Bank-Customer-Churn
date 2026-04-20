import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Create plots directory
os.makedirs('plots', exist_ok=True)

# Load data
df = pd.read_csv('European_Bank.csv')

# 1. Basic Info
print("--- Basic Info ---")
print(df.info())
print("\n--- Missing Values ---")
print(df.isnull().sum())
print("\n--- Statistics Summary ---")
print(df.describe())

# 2. Churn Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='Exited', data=df, palette='viridis')
plt.title('Churn Distribution (0: No, 1: Yes)')
plt.savefig('plots/churn_distribution.png')
plt.close()

# 3. Correlation Heatmap (numerical columns only)
plt.figure(figsize=(10, 8))
numeric_df = df.select_dtypes(include=['number'])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap')
plt.savefig('plots/correlation_heatmap.png')
plt.close()

# 4. Age vs Churn
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='Age', hue='Exited', kde=True, multiple="stack", palette='magma')
plt.title('Age Distribution by Churn')
plt.savefig('plots/age_vs_churn.png')
plt.close()

# 5. Geography vs Churn
plt.figure(figsize=(8, 6))
sns.countplot(x='Geography', hue='Exited', data=df, palette='Set2')
plt.title('Churn by Geography')
plt.savefig('plots/geography_vs_churn.png')
plt.close()

# 6. Gender vs Churn
plt.figure(figsize=(6, 5))
sns.countplot(x='Gender', hue='Exited', data=df, palette='Set1')
plt.title('Churn by Gender')
plt.savefig('plots/gender_vs_churn.png')
plt.close()

print("\nEDA completed. Plots saved to 'plots/' directory.")
