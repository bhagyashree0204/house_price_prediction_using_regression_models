def calculate_investment_score(price, area, location, age, parking):
    location_score = {
        "Mumbai": 95,
        "Bangalore": 90,
        "Pune": 85,
        "Hyderabad": 80,
        "Nashik": 65,
        "Nagpur": 60
    }.get(location, 70)

    age_score = max(0, 100 - age * 3)
    parking_score = parking * 10
    value_score = min(100, (area / price) * 1000000)

    score = (
        location_score * 0.35
        + age_score * 0.25
        + parking_score * 0.15
        + value_score * 0.25
    )

    return round(score, 2)