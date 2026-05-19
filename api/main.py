from fastapi import FastAPI

from api.schema import NewsRequest
from src.inference.predict_pipeline import PredictPipeline


app = FastAPI(
    title="SocialShield API",
    description="AI-Powered Fake News Detection API",
    version="1.0"
)


@app.get("/")

def home():

    return {
        "message": "SocialShield API Running"
    }


@app.post("/predict")

def predict_news(request: NewsRequest):

    pipeline = PredictPipeline()

    prediction, confidence = pipeline.predict(
        request.text
    )

    label = "Real News" if prediction == 1 else "Fake News"

    return {
        "prediction": label,
        "confidence": round(confidence * 100, 2)
    }