def recommend_properties(df, budget, location, bedrooms):
    result = df[df["price"] <= budget]

    if location != "Any":
        result = result[result["location"] == location]

    result = result[result["bedrooms"] >= bedrooms]

    result = result.copy()
    result["price_per_sqft"] = result["price"] / result["area"]

    result = result.sort_values(
        by=["price_per_sqft", "price"],
        ascending=[True, True]
    )

    return result.head(10)