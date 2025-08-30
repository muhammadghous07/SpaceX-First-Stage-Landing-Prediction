# import streamlit as st
# import pandas as pd
# import numpy as np
# import joblib
# import os
# import plotly.express as px
# import folium
# from streamlit_folium import st_folium

# MODEL_PATH = "models/best_model.joblib"
# DATA_CSV = "data/spacex_launches.csv"

# st.set_page_config(page_title="SpaceX First Stage Landing Predictor", layout="wide")

# st.title("SpaceX First Stage Landing Prediction — Demo")
# st.markdown("Interactive EDA + predict whether the first stage will land (probability) using saved model.")

# @st.cache_data
# def load_data():
#     if os.path.exists(DATA_CSV):
#         df = pd.read_csv(DATA_CSV, parse_dates=["date"], infer_datetime_format=True)
#         return df
#     return pd.DataFrame()

# df = load_data()

# # Sidebar: load model
# st.sidebar.header("Model")
# model = None
# if os.path.exists(MODEL_PATH):
#     model = joblib.load(MODEL_PATH)
#     st.sidebar.success("Loaded model: " + MODEL_PATH)
# else:
#     st.sidebar.warning("Model not found. Run train_model.py first.")

# tab1, tab2, tab3 = st.tabs(["Data / EDA", "Launchpad Map", "Predict"])

# with tab1:
#     st.header("Dataset preview")
#     st.dataframe(df.head(200))

#     # landing success rate per year
#     st.subheader("Landing success rate per year")
#     if not df.empty:
#         df_year = df[df["landing_success_any"].notnull()].groupby(df["date"].dt.year)["landing_success_any"].agg(["count", "mean"]).reset_index()
#         df_year.rename(columns={"mean": "success_rate", "count": "num_launches"}, inplace=True)
#         fig = px.bar(df_year, x="date", y="success_rate", hover_data=["num_launches"], labels={"date":"year","success_rate":"landing success rate"})
#         st.plotly_chart(fig, use_container_width=True)

#     st.subheader("Success by orbit")
#     if not df.empty:
#         orb = df.groupby("orbit")["landing_success_any"].mean().sort_values(ascending=False).reset_index()
#         fig2 = px.bar(orb, x="orbit", y="landing_success_any", labels={"landing_success_any":"success_rate"})
#         st.plotly_chart(fig2, use_container_width=True)

# with tab2:
#     st.header("Launchpad map")
#     # build folium map of known launchpads
#     map_df = df.dropna(subset=["launchpad_lat", "launchpad_lon"])[["launchpad_name","launchpad_lat","launchpad_lon"]].drop_duplicates()
#     if not map_df.empty:
#         m = folium.Map(location=[map_df.launchpad_lat.mean(), map_df.launchpad_lon.mean()], zoom_start=2)
#         for _, r in map_df.iterrows():
#             folium.Marker([r.launchpad_lat, r.launchpad_lon], popup=r.launchpad_name).add_to(m)
#         st_folium(m, width=800)
#     else:
#         st.info("No launchpad coordinates in dataset. Run data collection script.")

# with tab3:
#     st.header("Predict a new launch")
#     st.markdown("Enter features for a planned launch and get predicted landing probability (0-1).")
#     with st.form("predict_form"):
#         # default values: use medians from dataset if available
#         default_mass = float(df["total_payload_mass_kg"].median()) if "total_payload_mass_kg" in df and not df["total_payload_mass_kg"].isna().all() else 5000.0
#         payload_mass = st.number_input("Total payload mass (kg)", min_value=0.0, value=float(default_mass))
#         num_payloads = st.number_input("Number of payloads", min_value=0, value=1)
#         num_cores = st.number_input("Number of cores (typically 1)", min_value=1, value=1)
#         core_flights_mean = st.number_input("Mean previous flights of core(s)", min_value=0.0, value=0.0)
#         orbit_options = sorted([x for x in df["orbit"].dropna().unique()]) if "orbit" in df else []
#         orbit = st.selectbox("Orbit", options=["LEO","GTO","SSO","POLAR","MEO","HEO","ISS","other"] + orbit_options, index=0)
#         launchpad_options = sorted([x for x in df["launchpad_name"].dropna().unique()]) if "launchpad_name" in df else []
#         launchpad = st.selectbox("Launchpad", options=launchpad_options or ["LC-39A", "SLC-40", "VAFB-SLC-4E"])
#         rocket_options = sorted([x for x in df["rocket_name"].dropna().unique()]) if "rocket_name" in df else []
#         rocket = st.selectbox("Rocket", options=rocket_options or ["Falcon 9", "Falcon Heavy"])
#         year = st.number_input("Launch year", min_value=2006, max_value=2100, value=pd.Timestamp("today").year)
#         submitted = st.form_submit_button("Predict")
#     if submitted:
#         if model is None:
#             st.error("Model not available. Please train model first by running train_model.py")
#         else:
#             # build input DataFrame with same columns used in training
#             input_df = pd.DataFrame([{
#                 "total_payload_mass_kg": payload_mass,
#                 "num_payloads": num_payloads,
#                 "num_cores": num_cores,
#                 "core_flights_mean": core_flights_mean,
#                 "year": year,
#                 "orbit": orbit,
#                 "launchpad_name": launchpad,
#                 "rocket_name": rocket
#             }])
#             prob = model.predict_proba(input_df)[:, 1][0] if hasattr(model, "predict_proba") else None
#             pred = model.predict(input_df)[0]
#             st.write("Predicted class (1 = will land):", int(pred))
#             if prob is not None:
#                 st.progress(min(max(prob, 0.0), 1.0))
#                 st.write(f"Landing probability: {prob:.3f}")

# st.sidebar.markdown("---")
# st.sidebar.write("Project based on SpaceX API & Wikipedia (capstone brief).")



import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
import folium
from streamlit_folium import st_folium

MODEL_PATH = "models/best_model.joblib"
DATA_CSV = "data/spacex_launches.csv"

st.set_page_config(page_title="SpaceX First Stage Landing Predictor", layout="wide")

st.title("🚀 SpaceX First Stage Landing Prediction")
st.markdown("Interactive EDA + Predict whether the first stage will land (probability).")

@st.cache_data
def load_data():
    if os.path.exists(DATA_CSV):
        df = pd.read_csv(DATA_CSV, parse_dates=["date"])
        return df
    return pd.DataFrame()

df = load_data()

# Sidebar: load model
st.sidebar.header("Model")
model = None
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    st.sidebar.success(f"Loaded model from {MODEL_PATH}")
else:
    st.sidebar.warning("Model not found. Run train_model.py first.")

tab1, tab2, tab3 = st.tabs(["📊 Data / EDA", "🗺️ Launchpad Map", "🤖 Predict"])

# ================== TAB 1 ==================
with tab1:
    st.header("Dataset Preview")
    if not df.empty:
        st.dataframe(df.head(200))
    else:
        st.error("No dataset found. Run data_collection.py first.")

    if not df.empty:
        # Landing success rate per year
        st.subheader("Landing Success Rate per Year")
        df_year = df[df["landing_success_any"].notnull()].groupby(df["date"].dt.year)["landing_success_any"] \
            .agg(["count", "mean"]).reset_index()
        df_year.rename(columns={"mean": "success_rate", "count": "num_launches"}, inplace=True)
        fig = px.bar(df_year, x="date", y="success_rate",
                     hover_data=["num_launches"],
                     labels={"date": "Year", "success_rate": "Landing Success Rate"})
        st.plotly_chart(fig, use_container_width=True)

        # Success by orbit
        st.subheader("Success by Orbit")
        orb = df.groupby("orbit")["landing_success_any"].mean().sort_values(ascending=False).reset_index()
        fig2 = px.bar(orb, x="orbit", y="landing_success_any",
                      labels={"landing_success_any": "Success Rate"})
        st.plotly_chart(fig2, use_container_width=True)

# ================== TAB 2 ==================
with tab2:
    st.header("Launchpad Map")

    if not df.empty and {"launchpad_lat", "launchpad_lon"}.issubset(df.columns):
        map_df = df.dropna(subset=["launchpad_lat", "launchpad_lon"])[
            ["launchpad_name", "launchpad_lat", "launchpad_lon"]
        ].drop_duplicates()

        if not map_df.empty:
            m = folium.Map(location=[map_df.launchpad_lat.mean(), map_df.launchpad_lon.mean()], zoom_start=2)
            for _, r in map_df.iterrows():
                folium.Marker([r.launchpad_lat, r.launchpad_lon],
                              popup=r.launchpad_name).add_to(m)
            st_folium(m, width=800, height=500)
        else:
            st.info("No launchpad coordinates available in dataset.")
    else:
        st.warning("Dataset has no launchpad coordinates. Try re-running data_collection.py.")

# ================== TAB 3 ==================
with tab3:
    st.header("Predict a New Launch")
    st.markdown("Enter launch features to get a predicted landing probability.")

    if model is None:
        st.error("⚠️ Model not available. Please run train_model.py first.")
    else:
        with st.form("predict_form"):
            # Default values from dataset if available
            default_mass = float(df["total_payload_mass_kg"].median()) if "total_payload_mass_kg" in df and not df["total_payload_mass_kg"].isna().all() else 5000.0

            payload_mass = st.number_input("Total Payload Mass (kg)", min_value=0.0, value=default_mass)
            num_payloads = st.number_input("Number of Payloads", min_value=0, value=1)
            num_cores = st.number_input("Number of Cores", min_value=1, value=1)
            core_flights_mean = st.number_input("Mean Previous Flights of Cores", min_value=0.0, value=0.0)

            orbit_options = sorted(df["orbit"].dropna().unique()) if "orbit" in df else []
            orbit = st.selectbox("Orbit", options=orbit_options or ["LEO", "GTO", "ISS", "POLAR"])

            launchpad_options = sorted(df["launchpad_name"].dropna().unique()) if "launchpad_name" in df else []
            launchpad = st.selectbox("Launchpad", options=launchpad_options or ["LC-39A", "SLC-40"])

            rocket_options = sorted(df["rocket_name"].dropna().unique()) if "rocket_name" in df else []
            rocket = st.selectbox("Rocket", options=rocket_options or ["Falcon 9", "Falcon Heavy"])

            year = st.number_input("Launch Year", min_value=2006, max_value=2100, value=pd.Timestamp("today").year)

            submitted = st.form_submit_button("Predict")

        if submitted:
            input_df = pd.DataFrame([{
                "total_payload_mass_kg": payload_mass,
                "num_payloads": num_payloads,
                "num_cores": num_cores,
                "core_flights_mean": core_flights_mean,
                "year": year,
                "orbit": orbit,
                "launchpad_name": launchpad,
                "rocket_name": rocket
            }])

            prob = model.predict_proba(input_df)[:, 1][0] if hasattr(model, "predict_proba") else None
            pred = model.predict(input_df)[0]

            st.write(f"### Prediction: {'✅ Will Land' if pred == 1 else '❌ Will Not Land'}")
            if prob is not None:
                st.progress(min(max(prob, 0.0), 1.0))
                st.write(f"Landing Probability: **{prob*100:.2f}%**")
st.sidebar.markdown("---")
st.sidebar.write("Project based on SpaceX API & Capstone dataset.")
