import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

df = pd.read_csv("tested.csv")

print("=" * 50)
print("FIRST 5 ROWS")
print("=" * 50)
print(df.head())

print("\n" + "=" * 50)
print("DATASET SHAPE")
print("=" * 50)
print(df.shape)

print("\n" + "=" * 50)
print("COLUMN NAMES")
print("=" * 50)
print(df.columns.tolist())

print("\n" + "=" * 50)
print("DATASET INFO")
print("=" * 50)
print(df.info())

print("\n" + "=" * 50)
print("STATISTICAL SUMMARY")
print("=" * 50)
print(df.describe())

print("\n" + "=" * 50)
print("MISSING VALUES BEFORE CLEANING")
print("=" * 50)
print(df.isnull().sum())

if "Age" in df.columns:
    df["Age"] = df["Age"].fillna(df["Age"].median())

if "Embarked" in df.columns:
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

if "Cabin" in df.columns:
    df.drop("Cabin", axis=1, inplace=True)

print("\n" + "=" * 50)
print("MISSING VALUES AFTER CLEANING")
print("=" * 50)
print(df.isnull().sum())

print("\n" + "=" * 50)
print("SURVIVAL COUNTS")
print("=" * 50)
print(df["Survived"].value_counts())

plt.figure(figsize=(6, 4))
sns.countplot(x="Survived", data=df)
plt.title("Survival Distribution")
plt.tight_layout()
plt.savefig("survival_distribution.png")
plt.show()

plt.figure(figsize=(6, 4))
sns.countplot(x="Sex", hue="Survived", data=df)
plt.title("Gender vs Survival")
plt.tight_layout()
plt.savefig("gender_survival.png")
plt.show()

plt.figure(figsize=(6, 4))
sns.countplot(x="Pclass", hue="Survived", data=df)
plt.title("Passenger Class vs Survival")
plt.tight_layout()
plt.savefig("class_survival.png")
plt.show()

plt.figure(figsize=(8, 5))
sns.histplot(df["Age"], bins=25, kde=True)
plt.title("Age Distribution")
plt.tight_layout()
plt.savefig("age_distribution.png")
plt.show()

plt.figure(figsize=(8, 5))
sns.boxplot(x=df["Fare"])
plt.title("Fare Outliers")
plt.tight_layout()
plt.savefig("fare_outliers.png")
plt.show()

corr_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(10, 6))
sns.heatmap(
    corr_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

plt.figure(figsize=(8, 5))
sns.scatterplot(
    x="Age",
    y="Fare",
    hue="Survived",
    data=df
)
plt.title("Age vs Fare")
plt.tight_layout()
plt.savefig("age_fare_scatter.png")
plt.show()

print("\n" + "=" * 50)
print("KEY INSIGHTS")
print("=" * 50)
print("1. Female passengers generally had a higher survival rate.")
print("2. First-class passengers showed better survival chances.")
print("3. Ticket fare appears related to passenger class and survival.")
print("4. Most passengers were adults between 20 and 40 years old.")
print("5. Passenger class and gender are important factors influencing survival.")

print("\nEDA COMPLETED SUCCESSFULLY")