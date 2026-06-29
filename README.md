# ⚡ Electricity Demand Forecasting using Machine Learning

## Overview

This project predicts **next-hour household electricity demand** using a Machine Learning model built with **Random Forest Regression**. Historical electricity consumption data is preprocessed and transformed into meaningful features, enabling the model to forecast future power consumption accurately.

The application provides an interactive **Streamlit dashboard** for data exploration, visualization, and electricity demand prediction.

---

## Features

* Data preprocessing and cleaning
* Feature engineering
* Lag feature generation for time-series forecasting
* Random Forest Regression model
* Next-hour electricity demand prediction
* Interactive Streamlit dashboard
* Feature importance visualization
* Hourly electricity consumption analysis
* Model evaluation using MAE, RMSE, and R² Score

---

## Project Structure

```text
ElectricityForecast/
│
├── app.py
├── train.py
├── predict.py
├── requirements.txt
├── README.md
│
├── data/
│   └── electricity.csv
│
├── models/
│   └── model.pkl
│
└── utils/
    └── preprocessing.py
```

---

## Dataset

The project uses the **Individual Household Electric Power Consumption Dataset**.

Dataset Features:

* Date
* Time
* Global Active Power
* Global Reactive Power
* Voltage
* Global Intensity
* Sub Metering 1
* Sub Metering 2
* Sub Metering 3

Additional engineered features include:

* Hour
* Day
* Month
* Weekend
* Lag_1
* Lag_2
* Lag_3
* Rolling_Mean_3

Target Variable:

* Next Hour Global Active Power

---

## Machine Learning Workflow

1. Load dataset
2. Data cleaning
3. Missing value handling
4. Feature engineering
5. Lag feature creation
6. Train-test split
7. Random Forest model training
8. Model evaluation
9. Save trained model
10. Streamlit deployment

---

## Model

Algorithm:

* Random Forest Regressor

Evaluation Metrics:

* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)
* R² Score

Example Results:

* MAE: 0.2168
* RMSE: 0.4637
* R² Score: 0.8791

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Joblib
* Streamlit
* Plotly

---

## Installation

Clone the repository

```bash
git clone <repository-url>
cd ElectricityForecast
```

Install dependencies

```bash
pip install -r requirements.txt
```

Train the model

```bash
python train.py
```

Run the application

```bash
streamlit run app.py
```

---

## Dashboard Features

* Dataset Preview
* Dataset Statistics
* Hourly Electricity Consumption Graph
* Voltage Distribution
* Feature Importance Chart
* Next Hour Electricity Demand Prediction

---

## Future Improvements

* LSTM-based forecasting
* XGBoost integration
* Weather data integration
* Air Quality Index (AQI) features
* Real-time smart meter data
* Multi-day electricity forecasting
* Model deployment using FastAPI

---

## Learning Outcomes

This project demonstrates:

* Data preprocessing
* Time-series feature engineering
* Machine Learning model development
* Electricity demand forecasting
* Data visualization
* Model evaluation
* Streamlit application development

---

## Author

**Sai Pavan Mudrakola**

Bachelor of Technology (Computer Science and Engineering)

Lovely Professional University
