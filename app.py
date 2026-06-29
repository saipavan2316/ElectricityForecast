import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from utils.preprocessing import load_and_preprocess

st.set_page_config(
    page_title="Electricity Demand Forecasting",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Smart Electricity Demand Forecasting Dashboard")

st.caption(
    "Machine Learning based Next-Hour Electricity Demand Prediction using Random Forest"
)
st.markdown("---")
col1, col2, col3 = st.columns(3)

col1.metric("MAE", "0.2168")
col2.metric("RMSE", "0.4637")
col3.metric("R² Score", "0.8791")

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_model():
    return joblib.load("models/model.pkl")


model = load_model()

# -----------------------------
# Load Dataset
# -----------------------------
@st.cache_data
def load_data():
    return load_and_preprocess("data/electricity.csv").head(50000)


df = load_data()
features = [
    "Voltage",
    "Global_intensity",
    "Global_reactive_power",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
    "Hour",
    "Day",
    "Month",
    "Weekend",
    "Lag_1",
    "Lag_2",
    "Lag_3",
    "Rolling_Mean_3",
]

X = df[features]
y = df["Target"]

pred = model.predict(X)

df["Prediction"] = pred

# -----------------------------
# Sidebar
# -----------------------------
page = st.sidebar.radio(
    "Navigation",
    [
        "Dataset",
        "Visualizations",
        "Prediction"
    ]
)

# -----------------------------
# DATASET PAGE
# -----------------------------
if page == "Dataset":

    st.header("Dataset")

    st.write(f"Rows : {len(df)}")
    st.write(f"Columns : {len(df.columns)}")

    display_df = df.head(20).copy()

    st.dataframe(display_df, width="stretch")

    st.subheader("Dataset Statistics")

    st.dataframe(df.describe(), width="stretch")

# -----------------------------
# VISUALIZATIONS
# -----------------------------
elif page == "Visualizations":

    st.header("Data Visualizations")

    st.subheader("Hourly Average Power Consumption")

    hourly = (
        df.groupby("Hour")["Global_active_power"]
        .mean()
        .reset_index()
    )

    fig = px.line(
        hourly,
        x="Hour",
        y="Global_active_power",
        markers=True,
        title="Average Power Consumption by Hour"
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("Voltage Distribution")

    fig2 = px.histogram(
        df,
        x="Voltage",
        nbins=40,
        title="Voltage Distribution"
    )

    st.plotly_chart(fig2, width="stretch")

    st.subheader("Feature Importance")

    features = [
        "Voltage",
        "Global_intensity",
        "Global_reactive_power",
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3",
        "Hour",
        "Day",
        "Month",
        "Weekend",
        "Lag_1",
        "Lag_2",
        "Lag_3",
        "Rolling_Mean_3"
    ]

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    fig3 = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Random Forest Feature Importance"
    )

    st.plotly_chart(fig3, width="stretch")

    st.subheader("Actual vs Predicted")

    fig4 = px.line(
        df.head(300),
        y=["Target", "Prediction"],
        title="Actual vs Predicted Electricity Consumption"
    )

    st.plotly_chart(fig4, width="stretch")

# -----------------------------
# PREDICTION
# -----------------------------
else:

    st.header("Electricity Consumption Prediction")

    voltage = st.number_input(
        "Voltage",
        value=240.0
    )

    current = st.number_input(
        "Global Intensity",
        value=18.0
    )

    reactive = st.number_input(
        "Reactive Power",
        value=0.2
    )

    sm1 = st.number_input(
        "Sub Metering 1",
        value=0.0
    )

    sm2 = st.number_input(
        "Sub Metering 2",
        value=1.0
    )

    sm3 = st.number_input(
        "Sub Metering 3",
        value=17.0
    )

    hour = st.slider(
        "Hour",
        0,
        23,
        18
    )

    day = st.slider(
        "Day",
        1,
        31,
        15
    )

    month = st.slider(
        "Month",
        1,
        12,
        7
    )

    weekend = st.selectbox(
        "Weekend",
        [0, 1]
    )

    lag1 = st.number_input(
        "Previous Hour Consumption",
        value=4.0
    )

    lag2 = st.number_input(
        "2 Hours Ago Consumption",
        value=4.1
    )

    lag3 = st.number_input(
        "3 Hours Ago Consumption",
        value=3.9
    )

    rolling = st.number_input(
        "Rolling Mean (Last 3 Hours)",
        value=4.0
    )

    if st.button("Predict"):
        sample = pd.DataFrame({
            "Voltage": [voltage],
            "Global_intensity": [current],
            "Global_reactive_power": [reactive],
            "Sub_metering_1": [sm1],
            "Sub_metering_2": [sm2],
            "Sub_metering_3": [sm3],
            "Hour": [hour],
            "Day": [day],
            "Month": [month],
            "Weekend": [weekend],
            "Lag_1": [lag1],
            "Lag_2": [lag2],
            "Lag_3": [lag3],
            "Rolling_Mean_3": [rolling]
        })

        prediction = model.predict(sample)[0]

        st.metric(
            label="⚡ Next Hour Electricity Demand",
            value=f"{prediction:.3f} kW"
        )