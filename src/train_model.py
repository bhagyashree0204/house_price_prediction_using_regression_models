import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

from src.data_preprocessing import load_data, clean_data
from src.feature_engineering import add_features, encode_features
from src.evaluate_model import evaluate_model
from src.explainability import get_feature_importance


os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
os.makedirs("images", exist_ok=True)


df = load_data("data/housing.csv")
df = clean_data(df)
df = add_features(df)

df.to_csv("outputs/processed_housing_data.csv", index=False)

encoded_df = encode_features(df)

X = encoded_df.drop(["price", "price_per_sqft"], axis=1)
y = encoded_df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42)
}

if XGBOOST_AVAILABLE:
    models["XGBoost"] = XGBRegressor(
        n_estimators=200,
        learning_rate=0.08,
        max_depth=4,
        random_state=42
    )

results = {}
best_model = None
best_score = -999
best_model_name = ""

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = evaluate_model(y_test, predictions)
    results[name] = metrics

    if metrics["R2 Score"] > best_score:
        best_score = metrics["R2 Score"]
        best_model = model
        best_model_name = name

joblib.dump(best_model, "models/best_model.pkl")
joblib.dump(X.columns.tolist(), "models/feature_columns.pkl")

with open("outputs/metrics.json", "w") as file:
    json.dump(results, file, indent=4)

pred_df = pd.DataFrame({
    "Actual Price": y_test,
    "Predicted Price": best_model.predict(X_test)
})

pred_df.to_csv("outputs/predictions.csv", index=False)

plt.figure(figsize=(8, 5))
sns.barplot(x=list(results.keys()), y=[results[m]["R2 Score"] for m in results])
plt.title("Model Comparison by R2 Score")
plt.xlabel("Model")
plt.ylabel("R2 Score")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("images/model_comparison.png")
plt.close()

plt.figure(figsize=(8, 5))
sns.scatterplot(x=pred_df["Actual Price"], y=pred_df["Predicted Price"])
plt.title("Actual vs Predicted House Prices")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.tight_layout()
plt.savefig("images/prediction.png")
plt.close()

plt.figure(figsize=(10, 6))
sns.heatmap(df.select_dtypes(include="number").corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("images/feature_importance.png")
plt.close()

if hasattr(best_model, "feature_importances_"):
    importance_df = get_feature_importance(best_model, X.columns)
    importance_df.to_csv("outputs/feature_importance.csv", index=False)

print("Training completed successfully!")
print("Best Model:", best_model_name)
print("Best R2 Score:", best_score)
print("Model saved inside models/best_model.pkl")