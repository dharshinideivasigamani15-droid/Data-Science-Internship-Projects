import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

st.title("Iris Flower Prediction App")
st.write("Enter flower measurements to predict its species.")

# Load dataset
df = pd.read_csv("iris.csv")

# Train model
X = df.drop("species", axis=1)
y = df["species"]

model = RandomForestClassifier(random_state=42)
model.fit(X, y)

# User inputs
sepal_length = st.slider("Sepal Length", 4.0, 8.0, 5.1)
sepal_width = st.slider("Sepal Width", 2.0, 4.5, 3.5)
petal_length = st.slider("Petal Length", 1.0, 7.0, 1.4)
petal_width = st.slider("Petal Width", 0.1, 2.5, 0.2)

if st.button("Predict"):
    input_data = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=X.columns
    )

    prediction = model.predict(input_data)
    st.success(f"Predicted Species: {prediction[0]}")