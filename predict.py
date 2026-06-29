import joblib
import pandas as pd

MODEL_PATH = "models/model.pkl"


def load_model():
    return joblib.load(MODEL_PATH)


def predict(model, input_data):
    """
    input_data should be a DataFrame with these columns:
    Voltage
    Global_intensity
    Global_reactive_power
    Sub_metering_1
    Sub_metering_2
    Sub_metering_3
    Hour
    Day
    Month
    Weekend
    """
    prediction = model.predict(input_data)
    return prediction


if __name__ == "__main__":

    model = load_model()

    sample = pd.DataFrame({
        "Voltage": [240],
        "Global_intensity": [18],
        "Global_reactive_power": [0.2],
        "Sub_metering_1": [0],
        "Sub_metering_2": [1],
        "Sub_metering_3": [17],
        "Hour": [18],
        "Day": [15],
        "Month": [7],
        "Weekend": [0]
    })

    result = predict(model, sample)

    print("Predicted Power Consumption:")
    print(result[0])