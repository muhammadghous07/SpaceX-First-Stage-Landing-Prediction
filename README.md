# 🚀 SpaceX First Stage Landing Prediction

A machine learning project that predicts whether the **first stage of a SpaceX rocket will land successfully**.  
It uses data from the official [SpaceX REST API] and provides an **interactive Streamlit web app** for exploration and prediction.

---

## 📂 Project Structure

spacex-landing-prediction/
├─ data_collection.py # Fetch data from SpaceX API and build dataset
├─ train_model.py # Preprocess data, train models, save best pipeline
├─ app.py # Streamlit app for EDA + predictions
├─ requirements.txt # Python dependencies
├─ data/
│ └─ spacex_launches.csv # Dataset (generated after running data_collection.py)
├─ models/
│ └─ best_model.joblib # Trained ML pipeline (generated after training)
└─ README.md


---

## ⚙️ Installation & Setup

### 1. Create virtual environment
python -m venv .venv

### 2. Install dependencies
pip install -r requirements.txt

📊 Data Collection

Run the script to fetch latest SpaceX launch data from the API:

python data_collection.py
Creates data/spacex_launches.csv

Includes features: payload mass, orbit, rocket, launchpad (with lat/lon), core reuse info, and landing success.

🤖 Model Training

Train and evaluate machine learning models:

python train_model.py

Splits data into train/test sets

Performs GridSearch on RandomForest

Evaluates with F1-score, ROC-AUC, classification report

Saves best model to: models/best_model.joblib

🎯 Example Scenario

Inputs

Payload mass: 5000 kg

Number of payloads: 2

Number of cores: 2

Core flights mean: 0.06

Orbit: LEO

Launchpad: CCSFS SLC 40

Rocket: Falcon 9

Year: 2022

Expected Prediction

✅ Will Land

Probability: ~95%

📌 Requirements

Python 3.9+

See requirements.txt
 for full list
(pandas, scikit-learn, joblib, streamlit, plotly, folium)

📜 License

This project is for educational purposes (IBM Data Science Capstone style).
Data source: SpaceX API.