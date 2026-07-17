import pandas as pd


def merge_data(data):

    results = data["results"]
    races = data["races"]
    drivers = data["drivers"]
    constructors = data["constructors"]

    df = results.merge(
        races,
        on="raceId",
        how="left"
    )

    df = df.merge(
        drivers,
        on="driverId",
        how="left"
    )

    df = df.merge(
        constructors,
        on="constructorId",
        how="left"
    )

    return df