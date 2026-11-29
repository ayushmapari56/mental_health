# Wellness Signal — Student Mental Health Score Predictor

An interactive Streamlit machine learning app that estimates a student's non-clinical mental health score (`0–10`) from demographic, digital-habit, lifestyle, and perceived-stress inputs.

> **Disclaimer:** This tool is for educational and informational demonstration only and is not a medical or clinical diagnosis.

## Features

- **Live Score Prediction:** Instant predictions powered by the serialized scikit-learn pipeline (`Mental_Health_Model.pkl`).
- **Dataset Context:** Compares your score against the 5,000-student study dataset average (`6.23 / 10`) and percentile distribution.
- **What-If Scenarios:** Simulates how single habit changes (sleep, social media duration, physical activity, or stress) shift the predicted score.

## Project Structure

- `app.py` — Streamlit application and UI
- `.streamlit/config.toml` — Theme and server configuration
- `Mental_Health_Model.pkl` — Trained scikit-learn prediction pipeline
- `Student Social Media And Mental Health Impact.csv` — Reference dataset used for country options and score benchmarks
- `project.ipynb` — Exploratory data analysis, preprocessing, and model training notebook
- `requirements.txt` — Python dependencies

## Run Locally

```powershell
pip install -r requirements.txt
python -m streamlit run app.py
```
