
# GROUNDWATER ANALYSIS PROJECT

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

sns.set(style="whitegrid")


# 1. DATA PREPROCESSING


df = pd.read_csv("/Users/dhruvvatsa/Downloads/Indiareport.csv")

#i renamed the column names to keep it understandable.
df.columns = [
    "sl_no","state","district",
    "monsoon_rain","monsoon_other",
    "nonmonsoon_rain","nonmonsoon_other",
    "total_recharge","natural_discharge",
    "extractable_resource",
    "irrigation","industrial","domestic",
    "total_extraction",
    "domestic_2025","future_availability",
    "extraction_stage"
]

# Handle missing values
num_cols = df.select_dtypes(include=["number"]).columns
cat_cols = df.select_dtypes(include=["object"]).columns

df[num_cols] = df[num_cols].apply(lambda x: x.fillna(x.mean()))
df[cat_cols] = df[cat_cols].apply(lambda x: x.fillna(x.mode()[0]))

# New features
df["total_usage"] = df["irrigation"] + df["industrial"] + df["domestic"]
df["surplus"] = df["total_recharge"] - df["total_extraction"]

# Category
def category(x):
    if x < 70: return "Safe"
    elif x < 90: return "Semi-Critical"
    elif x < 100: return "Critical"
    else: return "Over-Exploited"

df["category"] = df["extraction_stage"].apply(category)


# 2. EDA(Exploratory Data Analysis)


print(df.head())
print(df.info())
print(df.describe())


# 3. visualizations using various charts

# 1. Histogram
plt.figure()
sns.histplot(df["total_recharge"])
plt.title("Distribution of Recharge")
plt.show()

# 2. Histogram
plt.figure()
sns.histplot(df["total_extraction"])
plt.title("Distribution of Extraction")
plt.show()

# 3. Bar plot (Top districts)
top = df.sort_values("extraction_stage", ascending=False).head(10)
plt.figure()
sns.barplot(x="extraction_stage", y="district", data=top)
plt.title("Top 10 Exploited Districts")
plt.show()

# 4. Pie chart
df["category"].value_counts().plot(kind="pie", autopct="%1.1f%%")
plt.title("Exploitation Categories")
plt.ylabel("")
plt.show()

# 5. Sector usage
df[["irrigation","industrial","domestic"]].sum().plot(kind="bar")
plt.title("Sector-wise Usage")
plt.show()

# 6. Scatter plot
plt.figure()
sns.scatterplot(x="total_recharge", y="total_extraction", data=df)
plt.title("Recharge vs Extraction")
plt.show()

# 7. Heatmap
plt.figure(figsize=(8,5))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()


# 4. SIMPLE LINEAR REGRESSION


X = df[["total_recharge"]]
y = df["total_extraction"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("R2 Score:", r2_score(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

# Regression plot
plt.figure()
plt.scatter(X_test, y_test)
plt.plot(X_test, y_pred)
plt.xlabel("Recharge")
plt.ylabel("Extraction")
plt.title("Linear Regression")
plt.show()












