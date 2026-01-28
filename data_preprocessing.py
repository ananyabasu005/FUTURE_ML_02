import pandas as pd

# Load CSV dataset
df = pd.read_csv("data/telco_churn.csv")

# Clean column names
df.columns = df.columns.str.strip()

# Fix TotalCharges column
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Convert target variable
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# Drop missing values
df.dropna(inplace=True)

print("✅ Preprocessing successful")
print("Shape:", df.shape)
print(df.head())
