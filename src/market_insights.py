def get_market_summary(df):
    most_expensive_location = (
        df.groupby("location")["price"]
        .mean()
        .sort_values(ascending=False)
        .index[0]
    )

    most_affordable_location = (
        df.groupby("location")["price"]
        .mean()
        .sort_values()
        .index[0]
    )

    avg_price_per_sqft = round((df["price"] / df["area"]).mean(), 2)

    return {
        "Most Expensive Location": most_expensive_location,
        "Most Affordable Location": most_affordable_location,
        "Average Price Per Sqft": avg_price_per_sqft,
        "Total Properties": len(df)
    }