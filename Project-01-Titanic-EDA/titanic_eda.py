
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load Titanic dataset
df = pd.read_csv("titanic.csv")

# Display first 5 rows
print("FIRST 5 ROWS")
print(df.head())

# Dataset information
print("\nDATASET INFORMATION")
print(df.info())

# Statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())


# Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Check duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())


# Fill missing age with median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill missing Embarked with mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin column because it has many missing values
df = df.drop(columns=["Cabin"])

# Remove duplicate records
df = df.drop_duplicates()

print("\nMISSING VALUES AFTER CLEANING")
print(df.isnull().sum())

print("\nDATA CLEANED SUCCESSFULLY!")


# GROUPING AND AGGREGATION ANALYSIS

# Survival based on gender
print("\nSURVIVAL BASED ON GENDER")
print(df.groupby("Sex")["Survived"].mean() * 100)

# Survival based on passenger class
print("\nSURVIVAL BASED ON PASSENGER CLASS")
print(df.groupby("Pclass")["Survived"].mean() * 100)

# Average age based on gender
print("\nAVERAGE AGE BASED ON GENDER")
print(df.groupby("Sex")["Age"].mean())

# Passenger count in each class
print("\nPASSENGER COUNT BY CLASS")
print(df.groupby("Pclass")["PassengerId"].count())

print("\nGROUPING ANALYSIS COMPLETED!")


# DATA VISUALIZATION

# 1. Survival Count
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Survived")
plt.title("Titanic Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.savefig("survival_count.png")
plt.show()

# 2. Survival by Gender
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Sex", hue="Survived")
plt.title("Survival by Gender")
plt.savefig("survival_gender.png")
plt.show()

# 3. Survival by Passenger Class
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Pclass", hue="Survived")
plt.title("Survival by Passenger Class")
plt.savefig("survival_class.png")
plt.show()

# 4. Age Distribution
plt.figure(figsize=(6, 4))
sns.histplot(data=df, x="Age", bins=20, kde=True)
plt.title("Passenger Age Distribution")
plt.savefig("age_distribution.png")
plt.show()

print("\nALL GRAPHS CREATED SUCCESSFULLY!")
