# 🛡️ SocialShield

### AI-Powered Social Media Monitoring & Fake News Detection Platform

SocialShield is a production-oriented AI platform designed to detect fake news and misleading social media content using Machine Learning and NLP techniques. The project transforms a research-backed framework into a deployable MLOps-enabled system with model tracking, REST APIs, Dockerized deployment, and real-time inference capabilities.

---

# 🚀 Features

* ✅ Fake News Detection using NLP
* ✅ TF-IDF Vectorization Pipeline
* ✅ Extra Trees Classifier
* ✅ FastAPI REST API
* ✅ MLflow Experiment Tracking
* ✅ Dockerized Deployment
* ✅ Modular MLOps Architecture
* ✅ Artifact & Metrics Tracking
* ✅ Confusion Matrix & ROC Curve Generation
* ✅ YAML-based Config Management
* ✅ Logging & Exception Handling
* ✅ Real-Time Inference API
* ✅ Swagger API Documentation

---

# 🧠 Research Foundation

This project is based on the research paper:

**“A Comparative Analysis of Social Media Monitoring Framework with AI Techniques”**

The research compared multiple ML algorithms for fake news detection and found that the **Extra Trees Classifier** achieved the highest performance with an accuracy of **92.78%**.

---

# 🏗️ System Architecture

```text
Dataset
   ↓
Data Cleaning & NLP Preprocessing
   ↓
TF-IDF Feature Engineering
   ↓
Extra Trees Classifier
   ↓
MLflow Experiment Tracking
   ↓
Model & Artifact Storage
   ↓
FastAPI Inference API
   ↓
Dockerized Deployment
```

---

# ⚙️ Tech Stack

## Machine Learning & NLP

* Python
* Scikit-learn
* NLTK
* TF-IDF Vectorization
* Extra Trees Classifier

## MLOps & Deployment

* MLflow
* FastAPI
* Docker
* Uvicorn

## Backend & Utilities

* Pydantic
* YAML Configs
* Logging System
* Custom Exception Handling

## Visualization

* Matplotlib
* Confusion Matrix
* ROC-AUC Curve

---

# 📂 Project Structure

```text
SocialShield/
│
├── api/
│   ├── main.py
│   └── schema.py
│
├── assets/
│
├── data/
│
├── frontend/
│
├── logs/
│
├── models/
│
├── src/
│   ├── ingestion/
│   ├── preprocessing/
│   ├── feature_engineering/
│   ├── training/
│   ├── evaluation/
│   ├── inference/
│   ├── utils/
│   └── config/
│
├── artifacts/
├── mlruns/
├── Dockerfile
├── requirements.txt
├── requirements-docker.txt
├── main.py
└── README.md
```

---

# 📊 Model Performance

| Metric    | Score  |
| --------- | ------ |
| Accuracy  | 92.78% |
| Precision | 0.8777 |
| Recall    | 0.8840 |
| F1-Score  | 0.8810 |

---

# 🧪 MLflow Experiment Tracking

SocialShield integrates MLflow for:

* Experiment Tracking
* Parameter Logging
* Metric Logging
* Artifact Management
* Model Versioning

Run MLflow UI:

```bash
mlflow ui
```

Open:

```text
http://127.0.0.1:5000
```

---

# 🔥 API Deployment

## Start FastAPI Server

```bash
uvicorn api.main:app --reload
```

---

# 📘 Swagger Documentation

Open:

```text
http://127.0.0.1:8000/docs
```

---

# 📦 Docker Deployment

## Build Docker Image

```bash
docker build -t socialshield .
```

## Run Container

```bash
docker run -p 8000:8000 socialshield
```

---

# 📰 Example API Request

## Endpoint

```text
POST /predict
```

## Request Body

```json
{
  "text": "NASA confirms signs of water on Mars"
}
```

## Response

```json
{
  "prediction": "Real News"
}
```

---

# 📈 Generated Artifacts

The system automatically generates:

* Model Checkpoints
* Metrics JSON
* Confusion Matrix
* ROC Curve
* Feature Importance Graphs
* MLflow Runs

---

# 📚 Datasets Used

## Fake & Real News Dataset

https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

## Sentiment140 Dataset

https://www.kaggle.com/datasets/kazanova/sentiment140

## Twitter Bot Detection Dataset

https://www.kaggle.com/datasets/goyaladi/twitter-bot-detection-dataset

---

# 🔮 Future Enhancements

* Transformer-based NLP Models (BERT/RoBERTa)
* Real-Time Twitter/X Monitoring
* Sentiment Analysis Module
* Bot Detection System
* Streamlit Frontend Dashboard
* Cloud Deployment (AWS/GCP)
* Kubernetes Orchestration
* CI/CD Pipelines
* Kafka Streaming
* Drift Detection & Monitoring

---

# 👨‍💻 Author

**Ashutosh Kumar Singh**
B.Tech CSIT | AI/ML Enthusiast | Researcher | MLOps Developer

* Research Contributor
* IEEE Project Presenter
* AI & NLP Developer
* Creator of “Suryamukhi” Smart Solar Tracking System

---

# ⭐ Acknowledgements

This project was inspired by ongoing research in:

* Fake News Detection
* Social Media Monitoring
* NLP-based Misinformation Analysis
* MLOps Engineering

Special thanks to the authors, mentors, and open-source AI community.

---

# 📜 License

This project is intended for educational, research, and portfolio purposes.
