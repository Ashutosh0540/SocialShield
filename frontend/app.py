import random
import requests
import pandas as pd
import streamlit as st
import plotly.express as px

from streamlit_autorefresh import st_autorefresh
from live_feed import sample_posts


API_URL = "http://127.0.0.1:8000/predict"


# AUTO REFRESH EVERY 5 SECONDS
st_autorefresh(
    interval=5000,
    key="socialshield_refresh"
)


# PAGE CONFIG
st.set_page_config(
    page_title="SocialShield",
    page_icon="🛡️",
    layout="wide"
)


# DARK STYLE
st.markdown("""
<style>

.main {
    background-color: #0E1117;
    color: white;
}

.stButton>button {
    width: 100%;
    border-radius: 10px;
    height: 3em;
    background-color: #00ADB5;
    color: white;
    font-size: 18px;
}

</style>
""", unsafe_allow_html=True)


# SIDEBAR
st.sidebar.title("🛡️ SocialShield")

st.sidebar.markdown("""
### Real-Time AI Monitoring Platform
""")


# TITLE
st.title("🛡️ SocialShield Live Monitoring")

st.markdown("""
### Real-Time Fake News Detection Dashboard
""")


# SESSION STATE
if "history" not in st.session_state:

    st.session_state.history = []


# RANDOM LIVE POST
live_post = random.choice(sample_posts)

st.subheader("Live Incoming Social Media Content")

st.info(live_post)


# API CALL
response = requests.post(
    API_URL,
    json={"text": live_post}
)

result = response.json()

prediction = result["prediction"]

confidence = result["confidence"]


# STORE HISTORY
st.session_state.history.append({

    "Content": live_post,
    "Prediction": prediction,
    "Confidence": confidence
})


# KPI CARDS
col1, col2 = st.columns(2)

with col1:

    st.metric(
        label="Prediction",
        value=prediction
    )

with col2:

    st.metric(
        label="Confidence",
        value=f"{confidence}%"
    )


# PROGRESS BAR
st.subheader("Confidence Level")

st.progress(int(confidence))


# ANALYTICS
history_df = pd.DataFrame(
    st.session_state.history
)


# PIE CHART
pie_chart = px.pie(
    history_df,
    names="Prediction",
    title="Prediction Distribution"
)

st.plotly_chart(
    pie_chart,
    use_container_width=True
)


# HISTORY TABLE
st.subheader("Live Monitoring Feed")

st.dataframe(
    history_df,
    use_container_width=True
)


# FOOTER
st.markdown("---")

st.caption(
    "Real-Time AI Monitoring System"
)