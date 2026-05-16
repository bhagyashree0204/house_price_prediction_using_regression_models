import pandas as pd


def add_features(df):
    df = df.copy()

    df["price_per_sqft"] = df["price"] / df["area"]
    df["total_rooms"] = df["bedrooms"] + df["bathrooms"]
    df["property_score"] = (
        df["area"] * 0.5
        + df["bedrooms"] * 100
        + df["bathrooms"] * 120
        + df["parking"] * 150
        - df["age"] * 50
    )

    return df


def encode_features(df):
    df = df.copy()
    df = pd.get_dummies(df, columns=["location", "furnishing"], drop_first=True)
    return df