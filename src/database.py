import sqlite3
from datetime import datetime


DB_PATH = "outputs/prediction_history.db"


def create_table():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            area INTEGER,
            bedrooms INTEGER,
            bathrooms INTEGER,
            location TEXT,
            age INTEGER,
            parking INTEGER,
            furnishing TEXT,
            predicted_price REAL,
            created_at TEXT
        )
    """)

    conn.commit()
    conn.close()


def insert_prediction(area, bedrooms, bathrooms, location, age, parking, furnishing, predicted_price):
    create_table()

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO prediction_history
        (area, bedrooms, bathrooms, location, age, parking, furnishing, predicted_price, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        area,
        bedrooms,
        bathrooms,
        location,
        age,
        parking,
        furnishing,
        predicted_price,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()


def get_prediction_history():
    create_table()

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM prediction_history ORDER BY id DESC")
    rows = cursor.fetchall()

    conn.close()
    return rows