import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Climate Temperature Prediction App",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 Climate Temperature Anomaly Prediction App")

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    df = pd.read_csv("global_temp_anomalies_noaa.csv")
    return df

df = load_data()

# ---------------- DATA PREVIEW ----------------
st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

# ---------------- DATA VISUALIZATION ----------------
st.subheader("📈 Temperature Trend Over Years")

fig = plt.figure()
plt.plot(df["year"], df["anomaly_degC"])
plt.xlabel("Year")
plt.ylabel("Temperature Anomaly (°C)")
plt.title("Global Temperature Anomaly Trend")
st.pyplot(fig)

# ---------------- MODEL TRAINING ----------------
X = df[["year"]]
y = df["anomaly_degC"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# ---------------- MODEL EVALUATION ----------------
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.subheader("📊 Model Performance")
st.write(f"MAE: {mae:.4f}")
st.write(f"R² Score: {r2:.4f}")

# ---------------- FUTURE PREDICTION ----------------
st.subheader("🔮 Predict Future Temperature Anomaly")

future_year = st.number_input(
    "Enter Year to Predict",
    min_value=1850,
    max_value=2100,
    value=2025
)

if st.button("Predict"):
    prediction = model.predict([[future_year]])
    st.success(f"Predicted Temperature Anomaly in {future_year}: {prediction[0]:.4f} °C")