
import pandas as pd

columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

df = pd.read_csv(
    "datasets/processed.cleveland.data",
    header=None,
    names=columns,
    na_values="?"
)

print("Dataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())
print("\nTarget Distribution:")
print(df["target"].value_counts().sort_index())

print("\nData Types:")
print(df.dtypes)
# Convert target into binary classification
df["target"] = (df["target"] > 0).astype(int)

print("\nBinary Target Distribution:")
print(df["target"].value_counts())
# Handle missing values using median
df["ca"] = df["ca"].fillna(df["ca"].median())
df["thal"] = df["thal"].fillna(df["thal"].median())

print("\nMissing Values After Cleaning:")
print(df.isnull().sum().sum())
# Save cleaned dataset
df.to_csv("datasets/heart_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")
# Load Diabetes dataset
diabetes_df = pd.read_csv("datasets/diabetes.csv")

print("\nDIABETES DATASET")
print("Dataset Shape:", diabetes_df.shape)

print("\nFirst 5 Records:")
print(diabetes_df.head())

print("\nMissing Values:")
print(diabetes_df.isnull().sum())

print("\nColumn Names:")
print(diabetes_df.columns.tolist())
print("\nDiabetes Target Distribution:")
print(diabetes_df["Outcome"].value_counts())

print("\nDiabetes Data Types:")
print(diabetes_df.dtypes)
# Check zero values in medical columns

zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

print("\nZero Values in Diabetes Dataset:")

for column in zero_columns:
    print(column, ":", (diabetes_df[column] == 0).sum())
    # Handle zero values in diabetes dataset

import numpy as np

zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

for column in zero_columns:
    diabetes_df[column] = diabetes_df[column].replace(0, np.nan)
    diabetes_df[column] = diabetes_df[column].fillna(
        diabetes_df[column].median()
    )

print("\nMissing Values After Diabetes Cleaning:")
print(diabetes_df.isnull().sum().sum())

# Save cleaned diabetes dataset
diabetes_df.to_csv("datasets/diabetes_cleaned.csv", index=False)

print("Cleaned diabetes dataset saved successfully!")
import numpy as np

zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

for column in zero_columns:
    diabetes_df[column] = diabetes_df[column].replace(0, np.nan)
    diabetes_df[column] = diabetes_df[column].fillna(
        diabetes_df[column].median()
    )

print("\nMissing Values After Diabetes Cleaning:")
print(diabetes_df.isnull().sum().sum())

diabetes_df.to_csv("datasets/diabetes_cleaned.csv", index=False)

print("Cleaned diabetes dataset saved successfully!")
# Load Breast Cancer Dataset

breast_df = pd.read_csv(
    "datasets/wdbc.data",
    header=None
)

print("\nBREAST CANCER DATASET")
print("Dataset Shape:", breast_df.shape)

print("\nFirst 5 Records:")
print(breast_df.head())

print("\nMissing Values:")
print(breast_df.isnull().sum().sum())

print("\nTarget Distribution:")
print(breast_df[1].value_counts())
# Clean Breast Cancer Dataset

breast_df = breast_df.drop(columns=[0])

breast_df[1] = breast_df[1].map({
    "B": 0,
    "M": 1
})

breast_df = breast_df.rename(columns={1: "target"})

print("\nBreast Cancer Dataset After Cleaning:")
print("Dataset Shape:", breast_df.shape)

print("\nTarget Distribution:")
print(breast_df["target"].value_counts())

print("\nMissing Values:")
print(breast_df.isnull().sum().sum())

# Save cleaned dataset
breast_df.to_csv("datasets/breast_cancer_cleaned.csv", index=False)

print("Cleaned breast cancer dataset saved successfully!")
# Verify all cleaned datasets

heart_df = pd.read_csv("datasets/heart_cleaned.csv")
diabetes_df = pd.read_csv("datasets/diabetes_cleaned.csv")
breast_df = pd.read_csv("datasets/breast_cancer_cleaned.csv")

print("\nFINAL DATASET VERIFICATION")

print("Heart Disease:", heart_df.shape)
print("Diabetes:", diabetes_df.shape)
print("Breast Cancer:", breast_df.shape)

print("\nMissing Values:")
print("Heart:", heart_df.isnull().sum().sum())
print("Diabetes:", diabetes_df.isnull().sum().sum())
print("Breast Cancer:", breast_df.isnull().sum().sum())