
import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Travel Budget Predictor",
    page_icon="✈️",
    layout="centered"
)

# ---------------- DARK THEME CSS ----------------

st.markdown("""
<style>

.stApp {
    background-color: #0e1117;
    color: white;
}

h1, h2, h3 {
    color: #00d4ff;
}

p, label, span {
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #161b22;
}

div[data-baseweb="select"] > div {
    background-color: #262730;
    color: white;
}

input {
    background-color: #262730 !important;
    color: white !important;
}

.stNumberInput button {
    background-color: #262730;
    color: white;
}

.stButton > button {
    background-color: #00a6d6;
    color: white;
    border-radius: 10px;
    border: none;
    height: 45px;
    width: 100%;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #008bb5;
    color: white;
}

[data-testid="stMetric"] {
    background-color: #161b22;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #30363d;
}

[data-testid="stMetricValue"] {
    color: #00d4ff;
}

hr {
    border-color: #30363d;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    return joblib.load("models/best_model_compressed.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("dataset/travel_budget_cleaned.csv")


try:
    model = load_model()
    df = load_data()

except Exception as e:
    st.error(f"Error loading model or dataset: {e}")
    st.stop()


# ---------------- HEADER ----------------

st.title("✈️ Travel Budget Predictor")

st.markdown(
    "### Plan your journey. Predict your travel expenses."
)

st.write(
    "Enter your travel details below to estimate "
    "your total trip budget."
)

st.divider()


# ---------------- INPUT SECTION ----------------

st.subheader("🌍 Travel Details")

col1, col2 = st.columns(2)

with col1:

    departure_city = st.selectbox(
        "Departure City",
        sorted(df["departure_city"].unique())
    )

    destination = st.selectbox(
        "Destination",
        sorted(df["destination"].unique())
    )

    trip_days = st.number_input(
        "Number of Trip Days",
        min_value=1,
        max_value=365,
        value=5
    )

    travellers = st.number_input(
        "Number of Travellers",
        min_value=1,
        max_value=50,
        value=2
    )

    travel_season = st.selectbox(
        "Travel Season",
        sorted(df["travel_season"].unique())
    )


with col2:

    hotel_category = st.selectbox(
        "Hotel Category",
        sorted(df["hotel_category"].unique())
    )

    transport_mode = st.selectbox(
        "Transport Mode",
        sorted(df["transport_mode"].unique())
    )

    food_preference = st.selectbox(
        "Food Preference",
        sorted(df["food_preference"].unique())
    )

    activity_level = st.selectbox(
        "Activity Level",
        sorted(df["activity_level"].unique())
    )

    estimated_distance = st.number_input(
        "Estimated Distance (KM)",
        min_value=0.0,
        max_value=10000.0,
        value=500.0,
        step=50.0
    )


st.divider()


# ---------------- PREDICTION ----------------

if st.button("🚀 Predict Travel Budget"):

    if departure_city == destination:
        st.warning(
            "Departure city and destination are the same. "
            "Please verify your selection."
        )

    input_data = pd.DataFrame([{
        "departure_city": departure_city,
        "destination": destination,
        "trip_days": trip_days,
        "number_of_travellers": travellers,
        "travel_season": travel_season,
        "hotel_category": hotel_category,
        "transport_mode": transport_mode,
        "food_preference": food_preference,
        "activity_level": activity_level,
        "estimated_distance_km": estimated_distance
    }])

    try:
        prediction = model.predict(input_data)[0]

        prediction = max(0, prediction)

        per_person = prediction / travellers

        st.success("Your travel budget prediction is ready!")

        st.subheader("💰 Estimated Travel Budget")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Total Estimated Budget",
                f"₹{prediction:,.2f}"
            )

        with col2:
            st.metric(
                "Budget Per Person",
                f"₹{per_person:,.2f}"
            )

        st.divider()

        st.subheader("📋 Your Trip Summary")

        summary = {
            "Departure City": departure_city,
            "Destination": destination,
            "Trip Duration": f"{trip_days} Days",
            "Travellers": travellers,
            "Travel Season": travel_season,
            "Hotel Category": hotel_category,
            "Transport Mode": transport_mode,
            "Food Preference": food_preference,
            "Activity Level": activity_level,
            "Distance": f"{estimated_distance} KM"
        }

        st.table(
            pd.DataFrame(
                summary.items(),
                columns=["Details", "Value"]
            )
        )

        st.info(
            "Note: This is an estimated budget generated "
            "by a machine learning model. Actual expenses "
            "may vary."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")


# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    "<center>✈️ Travel Budget Predictor | "
    "Machine Learning Project</center>",
    unsafe_allow_html=True
)
