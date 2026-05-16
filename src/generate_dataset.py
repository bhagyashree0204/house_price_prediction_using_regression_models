import os
import numpy as np
import pandas as pd

os.makedirs("data", exist_ok=True)

np.random.seed(42)

locations = ["Pune", "Mumbai", "Nashik", "Nagpur", "Bangalore", "Hyderabad"]
furnishing_types = ["Unfurnished", "Semi-Furnished", "Furnished"]

rows = []

for _ in range(1000):
    area = np.random.randint(500, 4000)
    bedrooms = np.random.randint(1, 6)
    bathrooms = np.random.randint(1, 5)
    age = np.random.randint(0, 25)
    parking = np.random.randint(0, 3)
    location = np.random.choice(locations)
    furnishing = np.random.choice(furnishing_types)

    location_multiplier = {
        "Mumbai": 8500,
        "Bangalore": 7200,
        "Pune": 6200,
        "Hyderabad": 5800,
        "Nashik": 4200,
        "Nagpur": 4000
    }[location]

    furnishing_bonus = {
        "Unfurnished": 0,
        "Semi-Furnished": 400000,
        "Furnished": 900000
    }[furnishing]

    price = (
        area * location_multiplier
        + bedrooms * 300000
        + bathrooms * 250000
        + parking * 350000
        + furnishing_bonus
        - age * 80000
        + np.random.randint(-500000, 500000)
    )

    price = max(price, 1500000)

    rows.append([
        area, bedrooms, bathrooms, location, age,
        parking, furnishing, price
    ])

df = pd.DataFrame(rows, columns=[
    "area", "bedrooms", "bathrooms", "location",
    "age", "parking", "furnishing", "price"
])

df.to_csv("data/housing.csv", index=False)

print("Synthetic housing dataset created successfully!")
print(df.head())
print("Total rows:", len(df))