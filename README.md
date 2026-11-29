# 🧠 Mental Health Score Predictor

An end-to-end machine learning project that estimates a student's non-clinical mental health score (`0–10`) from lifestyle, academic, social-media, and stress habits, and serves interactive predictions + what-if habit simulations through a **Streamlit** web app.

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-pipeline-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B.svg)](https://streamlit.io/)
[![Status](https://img.shields.io/badge/status-active-brightgreen.svg)](https://github.com/ayushmapari56/mental_health)

> **⚠️ Disclaimer:** This is an educational and learning project. It provides a non-clinical wellness indicator, **not** a medical or psychological diagnosis. Do not use it to make health decisions. If you are struggling, please reach out to a qualified professional or someone you trust.

---

## 📌 Table of Contents

- [Problem Statement](#-problem-statement)
- [Dataset](#-dataset)
- [Approach](#-approach)
- [Results](#-results)
- [Feature Importance & What-If Insights](#-feature-importance--what-if-insights)
- [Web App](#-web-app)
- [Project Structure](#-project-structure)
- [Run Locally](#-run-locally)
- [Limitations](#-limitations)
- [Future Work](#-future-work)
- [Author](#-author)

---

## 🎯 Problem Statement

Student lifestyle factors — screen time, phone unlocks, sleep duration, physical activity, study hours, and stress — are closely tied to daily well-being. This project explores:

- Can a supervised regression pipeline estimate a student's `Mental_Health_Score` from everyday habits?
- Which behavioral and lifestyle features carry the strongest predictive signal?
- How do single-habit changes (e.g., +1 hour of sleep or −1.5 hours of social media) shift the predicted score?

---

## 📊 Dataset

| Item | Details |
|---|---|
| **File** | `Student Social Media And Mental Health Impact.csv` |
| **Raw Shape** | 5,000 rows × 13 columns (0 missing values) |
| **Cleaned Shape** | 4,998 rows × 13 columns (2 duplicate rows dropped; negative `Physical_Activity_Hours` clipped at `0`) |
| **Coverage** | Students aged 18–24 across 110+ countries (`India`, `USA`, `Canada`, `Australia`, `UK`, `Germany`, `Turkey`, `Mexico`, `France`, and `Other`) |
| **Target** | `Mental_Health_Score` (continuous, range `3.60–9.40`, mean `6.23`, std `1.28`) |
| **Data Type** | Structured student survey / synthetic-style behavioral dataset |

**Key features:** `Age`, `Gender`, `Country` (`Grouped_country`), `Academic_Level`, `Most_Used_Platform`, `Purpose_Of_Use`, `Avg_Daily_Usage_Hours`, `Daily_Unlocks`, `Study_Hours`, `Physical_Activity_Hours`, `Sleep_Hours_Per_Night`, and `Stress_Level`.

> **Note on data quality:** Relationships across numeric features (such as daily social media hours, sleep, and mental health score) are relatively clean, and 22 records in `Physical_Activity_Hours` fell outside IQR bounds (including negative values down to `-0.4` that were clipped to `0.0` before modeling).

---

## 🔧 Approach

```text
Raw CSV (5,000 × 13)
  → Cleaning (drop 2 duplicates, clip Physical_Activity_Hours ≥ 0)
  → Feature Grouping (Top 9 countries + "Other" → Grouped_country)
  → 70 / 30 Train / Test Split (random_state=42)
  → ColumnTransformer Preprocessing Pipeline
  → Baseline (Linear Regression) vs Random Forest vs Tuned Random Forest (5-fold CV)
  → Joblib Serialization (Mental_Health_Model.pkl)
  → Interactive Streamlit UI (app.py)
```

- **EDA & Checks:** Target distribution, correlation heatmap, stress-level boxplots, platform counts, IQR outlier checks, and skewness inspection (`project.ipynb`).
- **Leakage-Safe Preprocessing:** Train/test split (`70/30`, `random_state=42`) is applied before fitting a scikit-learn `ColumnTransformer` + `Pipeline`:
  - `Study_Hours` (right-skewed, skew `0.44`): `FunctionTransformer(np.log1p)` + `StandardScaler`
  - Other numeric features (`Age`, `Avg_Daily_Usage_Hours`, `Daily_Unlocks`, `Physical_Activity_Hours`, `Sleep_Hours_Per_Night`): `StandardScaler`
  - Ordinal feature (`Stress_Level`): `OrdinalEncoder` (`Low` → `Medium` → `High` → `Very High`)
  - Nominal features (`Gender`, `Academic_Level`, `Most_Used_Platform`, `Purpose_Of_Use`, `Grouped_country`): `OneHotEncoder(handle_unknown="ignore")`
- **Modeling & Tuning:** Compared **Linear Regression** as a linear baseline against **Random Forest (default)** and **Random Forest (tuned)** via 5-fold `RandomizedSearchCV` (`n_iter=15`, `scoring="r2"`).
- **Best Exported Model:** Default `RandomForestRegressor(random_state=42)` outperformed the constrained `RandomizedSearchCV` grid (`max_depth=15, min_samples_split=5, min_samples_leaf=2, n_estimators=200`), so the full default `rf_pipeline` was serialized to `Mental_Health_Model.pkl`.

---

## 📈 Results

Evaluated on the held-out **30% test split** (1,500 rows from 4,998 cleaned records):

| Model | Test R² | Train R² | Test MAE | Test RMSE |
|---|---|---|---|---|
| Linear Regression (Baseline) | `0.7398` | `0.7237` | `0.5362` | `0.6760` |
| **Random Forest (Default — Deployed)** | **`0.8776`** | `0.9808` | **`0.3472`** | **`0.4637`** |
| Random Forest (RandomizedSearchCV Tuned) | `0.8650` | `0.9547` | `0.3689` | `0.4869` |

**Key Takeaways:**
- Switching from **Linear Regression** to **Random Forest** improved test **R²** from `0.7398` to **`0.8776`** (`+0.1378`) and reduced test **RMSE** by **31.4%** (`0.6760` → `0.4637`).
- Average prediction error (**MAE**) on unseen test samples is **`0.35`** points on a `0–10` scale.
- The default Random Forest exhibits higher train R² (`0.9808` vs `0.8776` test), reflecting tree flexibility on tabular patterns while still generalizing better than the depth-capped tuned variant.

---

## 🔍 Feature Importance & What-If Insights

Top impurity-based feature importances extracted from the deployed `RandomForestRegressor` pipeline (`Mental_Health_Model.pkl`):

| Feature | Importance |
|---|---|
| `Avg_Daily_Usage_Hours` | `69.1%` |
| `Sleep_Hours_Per_Night` | `10.2%` |
| `Daily_Unlocks` | `4.4%` |
| `Study_Hours` | `2.7%` |
| `Physical_Activity_Hours` | `2.6%` |
| `Age` | `1.6%` |

In the Streamlit app, **Model What-If Scenarios** batch-query the trained pipeline in real time to show how realistic adjustments (`+1 hr sleep / night`, `−1.5 hrs social media / day`, `+30 min physical activity`, or stepping down `Stress_Level`) alter your predicted score.

---

## 💻 Web App

The application in `app.py` provides:
- **Interactive Input Studio:** Profile (`Age`, `Gender`, `Country` with 110+ searchable options), Academic & Digital Habits, and Lifestyle & Perceived Stress controls.
- **Wellness Signal Gauge:** Real-time semicircular score gauge (`0–10`) with a dataset-average benchmark marker (`6.23`), status band (`Strained` / `Balanced` / `Strong`), average delta, and dataset percentile rank.
- **What-If Simulator:** Live counterfactual predictions computed directly from `Mental_Health_Model.pkl`.

---

## 📁 Project Structure

```text
mental_health/
├── .streamlit/
│   └── config.toml                                 # Dark Charcoal + Soft Blue Streamlit theme
├── app.py                                          # Streamlit application and SVG gauge UI
├── Mental_Health_Model.pkl                         # Trained scikit-learn preprocessing + RF pipeline
├── Student Social Media And Mental Health Impact.csv # Study dataset (5,000 records)
├── project.ipynb                                   # EDA, preprocessing, model comparison & export
├── requirements.txt                                # Python dependencies
├── .gitignore
└── README.md
```

---

## 🚀 Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/ayushmapari56/mental_health.git
cd mental_health

# 2. Create and activate a virtual environment
python -m venv venv
# Windows (PowerShell):
venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the Streamlit app
python -m streamlit run app.py
```

---

## 🚦 Limitations

- The dataset reflects structured/synthetic-style survey patterns rather than longitudinal clinical records.
- Model outputs capture **statistical associations**, not causal relationships.
- Predictions are wellness estimates (`0–10`), not a clinical or psychological diagnosis.
- Countries outside the top 9 frequencies are grouped into `"Other"`, so country-specific nuance is limited for underrepresented regions.

---

## 🔮 Future Work

- [ ] Add **SHAP** global summary plots and per-prediction feature contribution explanations
- [ ] Compare boosting models (**Gradient Boosting / XGBoost**) with unified k-fold cross-validation
- [ ] Add prediction intervals (quantile regression / tree variance) alongside point estimates
- [ ] Perform country-wise and demographic subgroup error analysis
- [ ] Add automated pytest suite and CI workflow

---

## 👤 Author

**Ayush Mapari** — [GitHub (@ayushmapari56)](https://github.com/ayushmapari56) · `ayushmapari970@gmail.com`

---

## 🙏 Acknowledgements

- **Dataset:** *Student Social Media And Mental Health Impact* (`Student Social Media And Mental Health Impact.csv`)
- **Stack:** Python, pandas, scikit-learn, joblib, Streamlit

⭐ If you found this project helpful, consider starring the repository!
