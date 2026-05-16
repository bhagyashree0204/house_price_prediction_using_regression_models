import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px

from src.recommendation_engine import recommend_properties
from src.investment_score import calculate_investment_score
from src.price_detector import detect_price_status
from src.market_insights import get_market_summary
from src.report_generator import generate_property_report


st.set_page_config(
    page_title="House Price Prediction",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background:
        radial-gradient(circle at top left, rgba(14,165,233,0.16), transparent 28%),
        radial-gradient(circle at top right, rgba(56,189,248,0.10), transparent 28%),
        linear-gradient(135deg, #020617 0%, #0f172a 50%, #111827 100%);
    color: white;
}

header {
    background: transparent !important;
}

.block-container {
    padding-top: 2rem;
}

h1, h2, h3 {
    color: #f8fafc !important;
}

.premium-card {
    background: linear-gradient(145deg, rgba(15,23,42,0.96), rgba(30,41,59,0.90));
    padding: 34px;
    border-radius: 28px;
    border: 1px solid rgba(148,163,184,0.16);
    box-shadow: 0 18px 50px rgba(0,0,0,0.48);
    margin-bottom: 24px;
}

.hero-title {
    font-size: 48px;
    font-weight: 900;
    background: linear-gradient(135deg, #e0f2fe, #38bdf8, #0ea5e9);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.15;
}

.hero-subtitle {
    color: #cbd5e1;
    font-size: 18px;
    margin-top: 12px;
    line-height: 1.6;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(15,23,42,0.95), rgba(30,41,59,0.9));
    padding: 22px;
    border-radius: 20px;
    border: 1px solid rgba(148,163,184,0.18);
    box-shadow: 0 12px 35px rgba(0,0,0,0.42);
}

[data-testid="stMetricValue"] {
    color: #38bdf8 !important;
    font-size: 28px !important;
    font-weight: 900 !important;
}

[data-testid="stMetricLabel"] {
    color: #cbd5e1 !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
}

.stTabs [data-baseweb="tab"] {
    background: rgba(30,41,59,0.9);
    border-radius: 16px;
    padding: 12px 18px;
    color: #e2e8f0;
    border: 1px solid rgba(148,163,184,0.18);
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #0369a1, #0284c7, #38bdf8);
    color: white !important;
}

.stButton > button {
    background: linear-gradient(135deg, #0369a1, #0284c7, #38bdf8);
    color: white;
    border: none;
    border-radius: 14px;
    padding: 12px 24px;
    font-weight: 800;
}

.stButton > button:hover {
    transform: scale(1.02);
}
</style>
""", unsafe_allow_html=True)


st.markdown(
    """
    <div class='premium-card'>
        <div class='hero-title'>
            🏠 House Price Prediction using Regression Models
        </div>
        <div class='hero-subtitle'>
            AI-powered real estate intelligence platform for property valuation,
            market insights, investment scoring, recommendations, and premium analytics visualization.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


model = joblib.load("models/best_model.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")
df = pd.read_csv("data/housing.csv")

with open("outputs/metrics.json", "r") as file:
    metrics = json.load(file)


CHART_LAYOUT = {
    "template": "plotly_dark",
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(15,23,42,0.55)",
    "font": dict(color="#e5e7eb", size=14),
    "title": dict(font=dict(size=23, color="#f8fafc"), x=0.02),
    "margin": dict(l=40, r=30, t=70, b=40),
    "legend": dict(
        bgcolor="rgba(15,23,42,0.4)",
        bordercolor="rgba(148,163,184,0.22)",
        borderwidth=1
    )
}


def style_chart(fig):
    fig.update_layout(**CHART_LAYOUT)

    fig.update_xaxes(
        showgrid=False,
        linecolor="rgba(148,163,184,0.30)",
        tickfont=dict(color="#cbd5e1")
    )

    fig.update_yaxes(
        gridcolor="rgba(148,163,184,0.12)",
        linecolor="rgba(148,163,184,0.30)",
        tickfont=dict(color="#cbd5e1")
    )

    return fig


def prepare_input(area, bedrooms, bathrooms, location, age, parking, furnishing):
    input_df = pd.DataFrame([{
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "location": location,
        "age": age,
        "parking": parking,
        "furnishing": furnishing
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


def predict_property_price(area, bedrooms, bathrooms, location, age, parking, furnishing):
    input_df = prepare_input(area, bedrooms, bathrooms, location, age, parking, furnishing)
    predicted_price = model.predict(input_df)[0]
    return round(float(predicted_price), 2)


tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📊 Market Insights",
    "💰 Price Prediction",
    "🏘️ Recommendations",
    "⚠️ Price Detector",
    "📈 Model Performance",
    "🧠 Feature Impact",
    "📄 Property Report"
])


with tab1:
    st.subheader("📊 Market Insights Dashboard")

    summary = get_market_summary(df)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Average Price", f"₹{df['price'].mean():,.0f}")
    col2.metric("Avg Price / Sqft", f"₹{summary['Average Price Per Sqft']:,.0f}")
    col3.metric("Most Expensive Area", summary["Most Expensive Location"])
    col4.metric("Most Affordable Area", summary["Most Affordable Location"])

    location_price = (
        df.groupby("location")["price"]
        .mean()
        .reset_index()
        .sort_values("price", ascending=False)
    )

    fig1 = px.bar(
        location_price,
        x="location",
        y="price",
        title="Location-wise Average Property Price",
        text_auto=".2s",
        color="price",
        color_continuous_scale="blues"
    )

    fig1.update_traces(
        marker_line_color="rgba(255,255,255,0.28)",
        marker_line_width=1,
        opacity=0.92,
        textposition="outside"
    )

    fig1 = style_chart(fig1)
    st.plotly_chart(fig1, use_container_width=True)

    fig2 = px.scatter(
        df,
        x="area",
        y="price",
        color="location",
        size="bedrooms",
        hover_data=["bathrooms", "furnishing", "age"],
        title="Area vs Price by Location",
        color_discrete_sequence=[
            "#38bdf8",
            "#0ea5e9",
            "#0284c7",
            "#0369a1",
            "#7dd3fc",
            "#bae6fd"
        ]
    )

    fig2.update_traces(
        marker=dict(
            line=dict(width=1, color="white"),
            opacity=0.82
        )
    )

    fig2 = style_chart(fig2)
    st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.histogram(
        df,
        x="price",
        nbins=40,
        title="Property Price Distribution",
        color_discrete_sequence=["#38bdf8"]
    )

    fig3.update_traces(
        marker_line_color="rgba(255,255,255,0.25)",
        marker_line_width=1,
        opacity=0.88
    )

    fig3 = style_chart(fig3)
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Dataset Preview")
    st.dataframe(df.head(30), use_container_width=True)


with tab2:
    st.subheader("💰 House Price Prediction")

    col1, col2 = st.columns(2)

    with col1:
        area = st.number_input("Area in sq ft", 300, 10000, 1500)
        bedrooms = st.slider("Bedrooms", 1, 6, 3)
        bathrooms = st.slider("Bathrooms", 1, 5, 2)
        age = st.slider("Property Age", 0, 30, 5)

    with col2:
        location = st.selectbox("Location", sorted(df["location"].unique()))
        parking = st.slider("Parking Spaces", 0, 3, 1)
        furnishing = st.selectbox("Furnishing", sorted(df["furnishing"].unique()))

    if st.button("Predict Price"):
        predicted_price = predict_property_price(
            area, bedrooms, bathrooms, location, age, parking, furnishing
        )

        investment_score = calculate_investment_score(
            predicted_price,
            area,
            location,
            age,
            parking
        )

        st.success(f"Estimated House Price: ₹{predicted_price:,.2f}")

        colA, colB = st.columns(2)
        colA.metric("Predicted Price", f"₹{predicted_price:,.0f}")
        colB.metric("Investment Score", f"{investment_score}/100")

        score_df = pd.DataFrame({
            "Category": ["Investment Score", "Remaining"],
            "Value": [investment_score, 100 - investment_score]
        })

        fig_score = px.pie(
            score_df,
            names="Category",
            values="Value",
            hole=0.62,
            title="Investment Score Visualization",
            color_discrete_sequence=["#38bdf8", "#334155"]
        )

        fig_score = style_chart(fig_score)
        st.plotly_chart(fig_score, use_container_width=True)


with tab3:
    st.subheader("🏘️ Property Recommendation Engine")

    budget = st.number_input("Enter Your Budget", 1000000, 50000000, 10000000)
    rec_location = st.selectbox("Preferred Location", ["Any"] + sorted(df["location"].unique()))
    rec_bedrooms = st.slider("Minimum Bedrooms", 1, 6, 2)

    recommendations = recommend_properties(df, budget, rec_location, rec_bedrooms)

    if len(recommendations) > 0:
        st.dataframe(recommendations, use_container_width=True)

        fig_rec = px.bar(
            recommendations,
            x="location",
            y="price",
            color="furnishing",
            title="Recommended Properties by Price",
            hover_data=["area", "bedrooms", "bathrooms"],
            text_auto=".2s",
            color_discrete_sequence=["#38bdf8", "#0ea5e9", "#0369a1"]
        )

        fig_rec.update_traces(
            marker_line_color="rgba(255,255,255,0.25)",
            marker_line_width=1,
            opacity=0.92,
            textposition="outside"
        )

        fig_rec = style_chart(fig_rec)
        st.plotly_chart(fig_rec, use_container_width=True)

    else:
        st.warning("No matching properties found.")


with tab4:
    st.subheader("⚠️ Overpriced / Underpriced Detector")

    col1, col2 = st.columns(2)

    with col1:
        detector_area = st.number_input("Detector Area", 300, 10000, 1500)
        detector_bedrooms = st.slider("Detector Bedrooms", 1, 6, 3)
        detector_bathrooms = st.slider("Detector Bathrooms", 1, 5, 2)
        detector_age = st.slider("Detector Property Age", 0, 30, 5)

    with col2:
        detector_location = st.selectbox("Detector Location", sorted(df["location"].unique()))
        detector_parking = st.slider("Detector Parking Spaces", 0, 3, 1)
        detector_furnishing = st.selectbox("Detector Furnishing", sorted(df["furnishing"].unique()))

    if st.button("Check Price Status"):
        detector_price = predict_property_price(
            detector_area,
            detector_bedrooms,
            detector_bathrooms,
            detector_location,
            detector_age,
            detector_parking,
            detector_furnishing
        )

        status, message = detect_price_status(detector_price, df, detector_location)

        st.metric("Predicted Price", f"₹{detector_price:,.2f}")

        avg_location_price = df[df["location"] == detector_location]["price"].mean()

        compare_df = pd.DataFrame({
            "Type": ["Predicted Price", "Average Location Price"],
            "Price": [detector_price, avg_location_price]
        })

        fig_compare = px.bar(
            compare_df,
            x="Type",
            y="Price",
            title="Predicted Price vs Local Market Average",
            text_auto=".2s",
            color="Type",
            color_discrete_sequence=["#38bdf8", "#0ea5e9"]
        )

        fig_compare.update_traces(
            marker_line_color="rgba(255,255,255,0.25)",
            marker_line_width=1,
            opacity=0.92,
            textposition="outside"
        )

        fig_compare = style_chart(fig_compare)
        st.plotly_chart(fig_compare, use_container_width=True)

        if status == "Overpriced":
            st.error(f"{status}: {message}")
        elif status == "Underpriced":
            st.info(f"{status}: {message}")
        else:
            st.success(f"{status}: {message}")


with tab5:
    st.subheader("📈 Model Performance")

    metrics_df = pd.DataFrame(metrics).T
    st.dataframe(metrics_df, use_container_width=True)

    metrics_plot_df = metrics_df.reset_index().rename(columns={"index": "Model"})

    if "R2 Score" in metrics_plot_df.columns:
        fig_perf = px.bar(
            metrics_plot_df,
            x="Model",
            y="R2 Score",
            title="Model Comparison by R² Score",
            text_auto=True,
            color="R2 Score",
            color_continuous_scale="blues"
        )

        fig_perf.update_traces(
            marker_line_color="rgba(255,255,255,0.25)",
            marker_line_width=1,
            opacity=0.92,
            textposition="outside"
        )

        fig_perf = style_chart(fig_perf)
        st.plotly_chart(fig_perf, use_container_width=True)

    if os.path.exists("images/model_comparison.png"):
        st.image("images/model_comparison.png", caption="Model Comparison")

    if os.path.exists("images/prediction.png"):
        st.image("images/prediction.png", caption="Actual vs Predicted Prices")

    if os.path.exists("images/correlation_heatmap.png"):
        st.image("images/correlation_heatmap.png", caption="Correlation Heatmap")


with tab6:
    st.subheader("🧠 Feature Impact Analysis")

    try:
        importance_df = pd.read_csv("outputs/feature_importance.csv")
        st.dataframe(importance_df, use_container_width=True)

        fig_impact = px.bar(
            importance_df.sort_values("Importance"),
            x="Importance",
            y="Feature",
            orientation="h",
            title="Feature Importance Ranking",
            color="Importance",
            color_continuous_scale="blues"
        )

        fig_impact.update_traces(
            marker_line_color="rgba(255,255,255,0.25)",
            marker_line_width=1,
            opacity=0.92
        )

        fig_impact = style_chart(fig_impact)
        st.plotly_chart(fig_impact, use_container_width=True)

    except FileNotFoundError:
        st.warning("Feature importance file not found.")


with tab7:
    st.subheader("📄 AI Property Report Generator")

    report_area = st.number_input("Report Area", 300, 10000, 1500)
    report_bedrooms = st.slider("Report Bedrooms", 1, 6, 3)
    report_bathrooms = st.slider("Report Bathrooms", 1, 5, 2)
    report_location = st.selectbox("Report Location", sorted(df["location"].unique()))
    report_age = st.slider("Report Property Age", 0, 30, 5)
    report_parking = st.slider("Report Parking", 0, 3, 1)
    report_furnishing = st.selectbox("Report Furnishing", sorted(df["furnishing"].unique()))

    if st.button("Generate Property Report"):
        report_price = predict_property_price(
            report_area,
            report_bedrooms,
            report_bathrooms,
            report_location,
            report_age,
            report_parking,
            report_furnishing
        )

        report_score = calculate_investment_score(
            report_price,
            report_area,
            report_location,
            report_age,
            report_parking
        )

        os.makedirs("outputs", exist_ok=True)

        report_path = "outputs/property_report.pdf"

        generate_property_report(report_path, {
            "Predicted Price": f"₹{report_price:,.2f}",
            "Investment Score": f"{report_score}/100",
            "Location": report_location,
            "Area": f"{report_area} sq ft",
            "Bedrooms": report_bedrooms,
            "Bathrooms": report_bathrooms,
            "Age": f"{report_age} years",
            "Parking": report_parking,
            "Furnishing": report_furnishing
        })

        st.success("Property report generated successfully!")

        with open(report_path, "rb") as pdf_file:
            st.download_button(
                "Download Property Report",
                pdf_file,
                "property_report.pdf",
                "application/pdf"
            )