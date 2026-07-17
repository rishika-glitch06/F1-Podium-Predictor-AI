import pandas as pd


def create_features(df):

    # Remove rows where target is missing
    df = df[df["positionOrder"].notna()].copy()

    # Target Variable
    df["podium"] = (df["positionOrder"] <= 3).astype(int)

    # Convert numeric columns
    numeric_cols = ["grid", "points", "laps", "fastestLapSpeed"]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Features (NO DATA LEAKAGE)
    features = [
        "grid",
        "points",
        "laps",
        "fastestLapSpeed"
    ]

    df = df[features + ["podium"]]

    df.fillna(0, inplace=True)

    return df