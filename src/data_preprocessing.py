import pandas as pd


def load_data(path="data/housing.csv"):
    df = pd.read_csv(path)
    return df


def clean_data(df):
    df = df.copy()

    df.drop_duplicates(inplace=True)

    for col in df.columns:
        if df[col].dtype == "object":
            df[col].fillna(df[col].mode()[0], inplace=True)
        else:
            df[col].fillna(df[col].median(), inplace=True)

    return df