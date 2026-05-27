import streamlit as st
import numpy as np
import pickle

# ------------------------------------------------
# Page Configuration
# ------------------------------------------------
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# ------------------------------------------------
# Load CSS
# ------------------------------------------------
with open("static/styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ------------------------------------------------
# Load Model
# ------------------------------------------------
model = pickle.load(open("models/DecisionTree_Regressor.pkl", "rb"))

# ------------------------------------------------
# Title
# ------------------------------------------------
st.markdown(
    "<h1 class='main-title'>🏠 House Price Prediction App</h1>",
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class='info-box'>
    Predict the Market Price of a House
    using Decision Tree Regression 🚀
    </div>
    """,
    unsafe_allow_html=True
)

# ------------------------------------------------
# Sidebar
# ------------------------------------------------
st.sidebar.header("⚙️ Model Information")
st.sidebar.success("Algorithm : Decision Tree Regressor")
st.sidebar.success("Hyperparameter Tuning : GridSearchCV")
st.sidebar.success("Dataset : House Price Dataset")

# ------------------------------------------------
# User Inputs
# ------------------------------------------------
st.subheader("🧾 Enter House Details")

col1, col2, col3 = st.columns(3)

with col1:
    area_sqft = st.number_input("Area (sq ft)", min_value=300, max_value=10000, value=1500, step=50)
    bedrooms = st.selectbox("Number of Bedrooms", [1, 2, 3, 4, 5])
    bathrooms = st.selectbox("Number of Bathrooms", [1, 2, 3])

with col2:
    floors = st.selectbox("Number of Floors", [1, 2, 3])
    house_age = st.slider("House Age (years)", min_value=0, max_value=50, value=10)
    garage_spaces = st.selectbox("Garage Spaces", [0, 1, 2, 3])

with col3:
    distance_to_city = st.slider("Distance to City (km)", min_value=1.0, max_value=50.0, value=10.0, step=0.5)
    school_rating = st.slider("Nearby School Rating", min_value=1.0, max_value=10.0, value=7.0, step=0.1)

# ------------------------------------------------
# Prediction
# ------------------------------------------------
if st.button("🎯 Predict House Price"):

    input_data = np.array([[
        area_sqft,
        bedrooms,
        bathrooms,
        floors,
        house_age,
        garage_spaces,
        distance_to_city,
        school_rating
    ]])

    predicted_price = model.predict(input_data)[0]

    st.markdown(
        f"""
        <div class='prediction-box'>
            🏡 Estimated House Price
            <br><br>
            <span>💰 ${predicted_price:,.0f} USD</span>
            <br><br>
            Based on {area_sqft} sq ft | {bedrooms} Bed | {bathrooms} Bath | {floors} Floor(s)
        </div>
        """,
        unsafe_allow_html=True
    )

    # Price range estimate
    lower = predicted_price * 0.92
    upper = predicted_price * 1.08
    st.info(f"📊 Estimated Price Range: **${lower:,.0f}** — **${upper:,.0f}** USD (±8% market variance)")

# ------------------------------------------------
# Feature Descriptions
# ------------------------------------------------
st.markdown("---")
st.subheader("📖 Feature Descriptions")

with st.expander("Area (sq ft)"):
    st.write("Total living area of the house in square feet. Larger area generally means higher price.")

with st.expander("Bedrooms & Bathrooms"):
    st.write("Number of bedrooms (1–5) and bathrooms (1–3) in the house.")

with st.expander("Floors"):
    st.write("Number of floors in the house (1–3).")

with st.expander("House Age"):
    st.write("Age of the house in years. Newer houses tend to have higher value.")

with st.expander("Garage Spaces"):
    st.write("Number of available garage parking spaces (0–3).")

with st.expander("Distance to City"):
    st.write("Distance from the house to the city center in kilometers. Closer = higher price.")

with st.expander("School Rating"):
    st.write("Rating (1–10) of the nearest school. Higher-rated school zones increase property value.")

# ------------------------------------------------
# Footer
# ------------------------------------------------
st.markdown(
    """
    <hr>
    <center>
    <h4>✨ Built using Streamlit, Scikit-Learn & GridSearchCV ✨</h4>
    </center>
    """,
    unsafe_allow_html=True
)
