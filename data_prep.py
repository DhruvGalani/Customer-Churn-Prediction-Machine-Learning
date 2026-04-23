# data_prep.py — Preprocessing + EDA

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

# Fix TotalCharges column
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df.dropna(subset=['TotalCharges'])

# Churn rate
print("Churn rate:", df['Churn'].value_counts(normalize=True) * 100)

# Churn by Contract Type
contract_churn = df.groupby(['Contract','Churn']).size().unstack()
contract_churn.plot(kind='bar', color=['#2d6a4f','#c84b31'], figsize=(8,5))
plt.title('Churn by Contract Type')
plt.tight_layout()
plt.savefig('contract_churn.png')
print("Saved: contract_churn.png")

# Correlation heatmap
df_enc = df.copy()
df_enc['Churn_bin'] = (df_enc['Churn'] == 'Yes').astype(int)
num_cols = ['tenure','MonthlyCharges','TotalCharges','Churn_bin']
sns.heatmap(df_enc[num_cols].corr(), annot=True, cmap='coolwarm')
plt.savefig('correlation.png')
print("Saved: correlation.png")