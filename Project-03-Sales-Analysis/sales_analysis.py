
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("sales_data.csv")

# Calculate total sales
df["Total_Sales"] = df["Quantity"] * df["Price"]

# Display dataset
print("SALES DATA")
print(df)

# Total revenue
print("\nTotal Revenue:", df["Total_Sales"].sum())

# Sales by product
print("\nSales by Product:")
print(df.groupby("Product")["Total_Sales"].sum())

# Sales by category
print("\nSales by Category:")
print(df.groupby("Category")["Total_Sales"].sum())

# Sales by region
print("\nSales by Region:")
print(df.groupby("Region")["Total_Sales"].sum())

# 1. Product Sales Chart
plt.figure(figsize=(9, 5))
sns.barplot(data=df, x="Product", y="Total_Sales")
plt.title("Sales by Product")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("product_sales.png")
plt.show()

# 2. Category Sales Chart
plt.figure(figsize=(7, 5))
sns.barplot(data=df, x="Category", y="Total_Sales")
plt.title("Sales by Category")
plt.tight_layout()
plt.savefig("category_sales.png")
plt.show()

# 3. Region Sales Chart
plt.figure(figsize=(7, 5))
sns.barplot(data=df, x="Region", y="Total_Sales")
plt.title("Sales by Region")
plt.tight_layout()
plt.savefig("region_sales.png")
plt.show()

print("\nSales Analysis Completed Successfully!")
