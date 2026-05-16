import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from src.database import insert_prediction


app = FastAPI(
    title="House Price Prediction API",
    description="FastAPI backend for real estate price prediction",
    version="1.0"
)

model = joblib.load("models/best_model.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")


class HouseInput(BaseModel):
    area: int
    bedrooms: int
    bathrooms: int
    location: str
    age: int
    parking: int
    furnishing: str


def prepare_input(data: HouseInput):
    input_df = pd.DataFrame([{
        "area": data.area,
        "bedrooms": data.bedrooms,
        "bathrooms": data.bathrooms,
        "location": data.location,
        "age": data.age,
        "parking": data.parking,
        "furnishing": data.furnishing
    }])

    input_df["total_rooms"] = input_df["bedrooms"] + input_df["bathrooms"]
    input_df["property_score"] = (
        input_df["area"] * 0.5
        + input_df["bedrooms"] * 100
        + input_df["bathrooms"] * 120
        + input_df["parking"] * 150
        - input_df["age"] * 50
    )

    input_df = pd.get_dummies(input_df)

    for col in feature_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[feature_columns]

    return input_df


@app.get("/")
def home():
    return {
        "message": "House Price Prediction API is running successfully"
    }


@app.post("/predict")
def predict_price(data: HouseInput):
    input_df = prepare_input(data)

    prediction = model.predict(input_df)[0]
    prediction = round(float(prediction), 2)

    insert_prediction(
        data.area,
        data.bedrooms,
        data.bathrooms,
        data.location,
        data.age,
        data.parking,
        data.furnishing,
        prediction
    )

    return {
        "predicted_price": prediction,
        "currency": "INR",
        "message": "Prediction generated successfully"
    }