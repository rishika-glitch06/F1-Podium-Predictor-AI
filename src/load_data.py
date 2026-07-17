from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/raw")


def load_data():
    datasets = {
        "drivers": pd.read_csv(DATA_PATH / "drivers.csv"),
        "races": pd.read_csv(DATA_PATH / "races.csv"),
        "results": pd.read_csv(DATA_PATH / "results.csv"),
        "constructors": pd.read_csv(DATA_PATH / "constructors.csv"),
        "qualifying": pd.read_csv(DATA_PATH / "qualifying.csv"),
        "circuits": pd.read_csv(DATA_PATH / "circuits.csv"),
    }

    return datasets