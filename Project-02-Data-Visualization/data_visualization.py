import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("iris.csv")

# Display Dataset
print("First 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nFlower Species Count:")
print(df["species"].value_counts())

# 1. Bar Chart
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="species")
plt.title("Flower Species Count")
plt.savefig("bar_chart.png")
plt.show()

# 2. Scatter Plot
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="sepal_length",
                y="petal_length", hue="species")
plt.title("Sepal Length vs Petal Length")
plt.savefig("scatter_plot.png")
plt.show()

# 3. Box Plot
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="species", y="petal_length")
plt.title("Petal Length Distribution")
plt.savefig("box_plot.png")
plt.show()

# 4. Heatmap
plt.figure(figsize=(7, 5))
sns.heatmap(df.select_dtypes(include="number").corr(),
            annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("heatmap.png")
plt.show()

print("\nAll Visualizations Completed Successfully!")