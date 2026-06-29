import pandas as pd


def load_and_preprocess(filepath):
    """
    Load and preprocess the Household Power Consumption dataset.
    """

    # Read dataset
    df = pd.read_csv(
        filepath,
        sep=";",
        low_memory=False,
        na_values=["?"]
    )

    # Combine Date and Time
    df["Datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H:%M:%S"
    )

    # Drop unused columns
    df.drop(columns=["Date", "Time"], inplace=True)

    # Convert all columns to numeric
    for column in df.columns:
        if column != "Datetime":
            df[column] = pd.to_numeric(df[column], errors="coerce")

    # Remove missing values
    df.dropna(inplace=True)
    # Lag Features
    df["Lag_1"] = df["Global_active_power"].shift(1)
    df["Lag_2"] = df["Global_active_power"].shift(2)
    df["Lag_3"] = df["Global_active_power"].shift(3)

    # Rolling Mean
    df["Rolling_Mean_3"] = (
        df["Global_active_power"]
        .rolling(window=3)
        .mean()
    )

    # Predict next hour
    df["Target"] = df["Global_active_power"].shift(-1)

    df.dropna(inplace=True)

    # Feature Engineering
    df["Hour"] = df["Datetime"].dt.hour
    df["Day"] = df["Datetime"].dt.day
    df["Month"] = df["Datetime"].dt.month
    df["Weekday"] = df["Datetime"].dt.weekday
    df["Weekend"] = df["Weekday"].isin([5, 6]).astype(int)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    # Datetime is no longer needed after feature engineering
    df.drop(columns=["Datetime"], inplace=True)
    return df


if __name__ == "__main__":
    data = load_and_preprocess("data/electricity.csv")

    print("\nDataset Shape:")
    print(data.shape)

    print("\nColumns:")
    print(data.columns.tolist())

    print("\nFirst Five Rows:")
    print(data.head())