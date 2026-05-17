import requests
import streamlit as st


API_URL = "http://127.0.0.1:8000/predict"


st.set_page_config(
    page_title="SocialShield",
    layout="centered"
)

st.title("🛡️ SocialShield")
st.subheader("AI-Powered Fake News Detection")

user_input = st.text_area(
    "Enter News / Social Media Content"
)

if st.button("Analyze"):

    if user_input.strip():

        response = requests.post(
            API_URL,
            json={"text": user_input}
        )

        result = response.json()

        prediction = result["prediction"]

        st.success(f"Prediction: {prediction}")

    else:

        st.warning("Please enter some text.")