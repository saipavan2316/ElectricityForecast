import os
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from utils.preprocessing import load_and_preprocess


def train_model():
    print("Loading dataset...")

    df = load_and_preprocess("data/electricity.csv")
    # Use only first 50,000 rows for faster training
    df = df.head(50000)

    # Features
    X = df[
        [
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
    ]

    # Target
    y = df["Target"]

    # Time-based train/test split
    split = int(len(df) * 0.8)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    print("Training Random Forest...")

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    print("\nModel Performance")
    print("-" * 30)
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R²   : {r2:.4f}")

    os.makedirs("models", exist_ok=True)

    joblib.dump(model, "models/model.pkl")

    print("\nModel saved successfully!")
    print("Location: models/model.pkl")


if __name__ == "__main__":
    train_model()