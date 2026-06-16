import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

#Loading the dataset from the seaborn library
df=sns.load_dataset('tips')
print("First 5 rows")
print(df.head())
print("\n dataset information")
print(df.info())
print("statistical summary of a data set")
print(df.describe())
print("\nMissing Values:")
print(df.isnull().sum())
# Data Cleaning 
df = df.drop_duplicates()
# Pandas Analysis

# Average bill per day
print("\nAverage total bill per day:")
print(df.groupby("day")["total_bill"].mean())

# Average tip by gender
print("\nAverage tip by gender:")
print(df.groupby("sex")["tip"].mean())

# Data Visualizations

# 1. Total Bill Distribution
plt.figure(figsize=(7,5))
sns.histplot(df["total_bill"], kde=True)
plt.title("Total Bill Distribution",fontsize=14)
plt.xlabel("Total Bill Amount")
plt.ylabel("Number of customers")
plt.show()

# 2. Tip Boxplot
plt.figure(figsize=(6,4))
plt.boxplot(x=df["tip"])
plt.title("Tip Distribution(Outliers check)",fontsize=14)
plt.xlabel("Tip Amount")
plt.show()

# 3. Count of days
plt.figure(figsize=(6,4))
sns.countplot(x=df["day"])
plt.title("Number of Bills per Day",fontsize=14)
plt.xlabel("Day of week")
plt.ylabel("Number of bills")
plt.show()

# 4. Heatmap (correlation)
plt.figure(figsize=(6,4))
sns.heatmap(df.corr(numeric_only=True), annot=True,cmap="coolwarm")
plt.title("Correlation Heatmap",fontsize=14)
plt.show()