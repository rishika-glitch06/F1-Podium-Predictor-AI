import os
import joblib
import pandas as pd

# -----------------------------
# Project Paths
# -----------------------------

ROOT_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

MODEL_PATH = os.path.join(
    ROOT_DIR,
    "models",
    "f1_model.pkl"
)

history = []

# -----------------------------
# Load Model
# -----------------------------

def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)

# -----------------------------
# Prepare Input
# -----------------------------

def prepare_input(
    grid,
    points,
    laps,
    fastest_speed,
):

    return pd.DataFrame({
        "grid": [grid],
        "points": [points],
        "laps": [laps],
        "fastestLapSpeed": [fastest_speed]
    })

# -----------------------------
# Prediction
# -----------------------------

def predict(
    model,
    input_df,
):

    prediction = int(model.predict(input_df)[0])

    probability = float(
        model.predict_proba(input_df)[0][1]
    )

    history.append({
        "Prediction": len(history) + 1,
        "Probability": round(probability * 100, 2),
        "Result": "Podium" if prediction == 1 else "Non Podium"
    })

    return prediction, probability

# -----------------------------
# History
# -----------------------------

def get_history():
    return history


def clear_history():
    history.clear()


def export_history():

    if not history:
        return None

    path = os.path.join(
        ROOT_DIR,
        "prediction_history.csv"
    )

    pd.DataFrame(history).to_csv(
        path,
        index=False
    )

    return path