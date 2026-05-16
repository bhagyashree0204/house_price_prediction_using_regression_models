def detect_price_status(predicted_price, df, location):
    location_df = df[df["location"] == location]

    if location_df.empty:
        return "Normal", "No strong location comparison available."

    avg_location_price = location_df["price"].mean()

    if predicted_price > avg_location_price * 1.25:
        return "Overpriced", "This property appears expensive compared to similar properties in this location."

    elif predicted_price < avg_location_price * 0.85:
        return "Underpriced", "This property may be a good value opportunity compared to the local market."

    else:
        return "Fair Price", "This property is priced close to the market range."