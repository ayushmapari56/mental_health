"""Streamlit UI for the Student Mental Health Score Predictor."""

from __future__ import annotations

import math
from pathlib import Path
import warnings

import joblib
import pandas as pd
import sklearn.compose._column_transformer as _ct
import streamlit as st

# Compatibility shim for loading models saved with scikit-learn 1.6.x on 1.7.x+
if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass

    _ct._RemainderColsList = _RemainderColsList

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "Mental_Health_Model.pkl"
DATASET_PATH = BASE_DIR / "Student Social Media And Mental Health Impact.csv"

TOP_COUNTRIES = [
    "Other",
    "India",
    "USA",
    "Canada",
    "Australia",
    "UK",
    "Germany",
    "Mexico",
    "Turkey",
    "France",
]

PLATFORMS = [
    "Instagram",
    "TikTok",
    "YouTube",
    "Facebook",
    "Snapchat",
    "Twitter",
    "LinkedIn",
    "WhatsApp",
    "WeChat",
    "LINE",
    "KakaoTalk",
    "VKontakte",
]

ACADEMIC_LEVELS = ["High School", "Undergraduate", "Graduate"]
PURPOSES = ["Entertainment", "Education", "Networking", "News"]
STRESS_LEVELS = ["Low", "Medium", "High", "Very High"]
DEFAULT_MEAN_SCORE = 6.23
LOW_DATA_THRESHOLD = 30

DEFAULT_INPUTS: dict[str, object] = {
    "age": 21,
    "gender": "Male",
    "country": "India",
    "academic_level": "Undergraduate",
    "most_used_platform": "Instagram",
    "purpose_of_use": "Entertainment",
    "avg_daily_usage_hours": 4.5,
    "daily_unlocks": 80,
    "study_hours": 3.5,
    "physical_activity_hours": 1.5,
    "sleep_hours_per_night": 7.0,
    "stress_level": "Medium",
}

PRESETS: dict[str, dict[str, object]] = {
    "Low Sleep & High Screen": {
        "age": 20,
        "gender": "Male",
        "country": "India",
        "academic_level": "Undergraduate",
        "most_used_platform": "TikTok",
        "purpose_of_use": "Entertainment",
        "avg_daily_usage_hours": 7.5,
        "daily_unlocks": 220,
        "study_hours": 2.0,
        "physical_activity_hours": 0.6,
        "sleep_hours_per_night": 4.8,
        "stress_level": "High",
    },
    "High Academic Stress": {
        "age": 22,
        "gender": "Female",
        "country": "USA",
        "academic_level": "Graduate",
        "most_used_platform": "Instagram",
        "purpose_of_use": "Networking",
        "avg_daily_usage_hours": 5.5,
        "daily_unlocks": 165,
        "study_hours": 6.5,
        "physical_activity_hours": 0.8,
        "sleep_hours_per_night": 5.4,
        "stress_level": "Very High",
    },
    "Well-Rested & Active": {
        "age": 21,
        "gender": "Female",
        "country": "Canada",
        "academic_level": "Undergraduate",
        "most_used_platform": "LinkedIn",
        "purpose_of_use": "Education",
        "avg_daily_usage_hours": 2.0,
        "daily_unlocks": 70,
        "study_hours": 4.0,
        "physical_activity_hours": 2.4,
        "sleep_hours_per_night": 8.2,
        "stress_level": "Low",
    },
}

st.set_page_config(
    page_title="Wellness Signal — Mental Health Predictor",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner=False)
def load_model():
    """Load the serialized scikit-learn pipeline once and cache it in memory."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_dataset_context() -> tuple[list[str], float, list[float], dict[str, int]]:
    """Read unique countries, dataset mean score, reference scores, and country row counts."""
    if not DATASET_PATH.exists():
        countries = sorted(c for c in TOP_COUNTRIES if c != "Other") + ["Other"]
        return countries, DEFAULT_MEAN_SCORE, [], {}

    df = pd.read_csv(DATASET_PATH, usecols=["Country", "Mental_Health_Score"])
    cleaned_countries = df["Country"].dropna().astype(str).str.strip()
    country_counts = cleaned_countries.value_counts().to_dict()

    unique_countries = sorted(c for c in country_counts if c != "Other")
    unique_countries.append("Other")

    scores = sorted(float(s) for s in df["Mental_Health_Score"].dropna())
    mean_score = round(sum(scores) / len(scores), 2) if scores else DEFAULT_MEAN_SCORE
    return unique_countries, mean_score, scores, country_counts


def init_session_state(countries: list[str]) -> None:
    """Populate session state defaults once so presets and reset work seamlessly."""
    fallback_country = "India" if "India" in countries else countries[0]
    for key, val in DEFAULT_INPUTS.items():
        if key not in st.session_state:
            st.session_state[key] = fallback_country if key == "country" else val


def apply_input_state(values: dict[str, object], countries: list[str]) -> None:
    """Apply a preset or default dictionary to widget session state."""
    for key, val in values.items():
        if key == "country" and val not in countries:
            st.session_state[key] = countries[0]
        else:
            st.session_state[key] = val


def compute_percentile(score: float, reference_scores: list[float]) -> int | None:
    """Return the approximate percentile rank of score within dataset scores."""
    if not reference_scores:
        return None
    below_or_equal = sum(1 for val in reference_scores if val <= score)
    return round((below_or_equal / len(reference_scores)) * 100)


def build_feature_row(
    *,
    age: int,
    gender: str,
    country: str,
    academic_level: str,
    most_used_platform: str,
    purpose_of_use: str,
    avg_daily_usage_hours: float,
    daily_unlocks: int,
    study_hours: float,
    physical_activity_hours: float,
    sleep_hours_per_night: float,
    stress_level: str,
) -> dict[str, object]:
    """Create a single feature dict matching the trained pipeline schema."""
    grouped_country = country if country in TOP_COUNTRIES else "Other"
    return {
        "Age": age,
        "Gender": gender,
        "Country": country,
        "Academic_Level": academic_level,
        "Most_Used_Platform": most_used_platform,
        "Purpose_Of_Use": purpose_of_use,
        "Avg_Daily_Usage_Hours": avg_daily_usage_hours,
        "Daily_Unlocks": daily_unlocks,
        "Study_Hours": study_hours,
        "Physical_Activity_Hours": physical_activity_hours,
        "Sleep_Hours_Per_Night": sleep_hours_per_night,
        "Stress_Level": stress_level,
        "Grouped_country": grouped_country,
    }


def band_details(score: float) -> tuple[str, str, str, str]:
    """Return (label, accent_hex, badge_bg, description) for a predicted score."""
    if score < 4.0:
        return (
            "Strained",
            "#E08A79",
            "rgba(224, 138, 121, 0.14)",
            "Current habits indicate noticeable strain. More consistent sleep, lower stress, or less daily screen time may offer meaningful relief.",
        )
    if score < 7.0:
        return (
            "Balanced",
            "#D4B46A",
            "rgba(212, 180, 106, 0.14)",
            "Your signal sits in a steady middle range. Modest improvements in sleep, movement, or screen habits can lift it further.",
        )
    return (
        "Strong",
        "#5EC29B",
        "rgba(94, 194, 155, 0.14)",
        "Your current routine supports a resilient wellness signal. Keep reinforcing the sleep, activity, and stress habits working for you.",
    )


def compute_what_if_scenarios(
    model, base_row: dict[str, object], base_score: float
) -> list[tuple[str, float, float]]:
    """Run batched what-if scenarios and sort by largest impact first."""
    scenarios: list[tuple[str, dict[str, object]]] = []

    sleep = float(base_row["Sleep_Hours_Per_Night"])
    if sleep < 8.5:
        r = dict(base_row)
        r["Sleep_Hours_Per_Night"] = min(10.0, sleep + 1.0)
        scenarios.append(("+1 hr sleep / night", r))

    usage = float(base_row["Avg_Daily_Usage_Hours"])
    if usage > 1.5:
        r = dict(base_row)
        r["Avg_Daily_Usage_Hours"] = max(0.0, usage - 1.5)
        scenarios.append(("−1.5 hrs social media / day", r))

    activity = float(base_row["Physical_Activity_Hours"])
    if activity < 3.0:
        r = dict(base_row)
        r["Physical_Activity_Hours"] = min(6.0, activity + 0.5)
        scenarios.append(("+30 min physical activity", r))

    if base_row["Stress_Level"] != "Low":
        next_stress = {"Very High": "High", "High": "Medium", "Medium": "Low"}[
            str(base_row["Stress_Level"])
        ]
        r = dict(base_row)
        r["Stress_Level"] = next_stress
        scenarios.append((f"Lower stress to {next_stress}", r))

    if not scenarios:
        return []

    batch_df = pd.DataFrame([row for _, row in scenarios])
    preds = model.predict(batch_df)
    results = []
    for (label, _), pred in zip(scenarios, preds):
        new_score = round(max(0.0, min(10.0, float(pred))), 2)
        results.append((label, new_score, round(new_score - base_score, 2)))

    results.sort(key=lambda item: (-abs(item[2]), -item[2]))
    return results


def build_gauge_svg(score: float, mean_score: float, accent_color: str) -> str:
    """Return a crisp, zero-flicker SVG semicircular gauge with a dataset average marker."""
    pct = max(0.0, min(100.0, (score / 10.0) * 100.0))
    angle = math.pi * (1.0 - max(0.0, min(10.0, mean_score)) / 10.0)
    cx, cy = 120.0, 130.0
    x1 = cx + 85.0 * math.cos(angle)
    y1 = cy - 85.0 * math.sin(angle)
    x2 = cx + 107.0 * math.cos(angle)
    y2 = cy - 107.0 * math.sin(angle)

    return (
        '<div class="gauge-wrap">'
        '<svg viewBox="0 0 240 146" class="gauge-svg" role="img" '
        f'aria-label="Predicted wellness score {score:.2f} out of 10">'
        '<path d="M 24 130 A 96 96 0 0 1 216 130" class="gauge-track" pathLength="100" />'
        f'<path d="M 24 130 A 96 96 0 0 1 216 130" class="gauge-fill" pathLength="100" '
        f'style="stroke:{accent_color};stroke-dasharray:{pct:.2f} 100;" />'
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        'class="gauge-avg-tick" />'
        '<text x="24" y="144" class="gauge-scale" text-anchor="middle">0</text>'
        '<text x="120" y="22" class="gauge-scale" text-anchor="middle">5</text>'
        '<text x="216" y="144" class="gauge-scale" text-anchor="middle">10</text>'
        '</svg>'
        '<div class="gauge-readout">'
        f'<span class="gauge-score">{score:.2f}</span>'
        '<span class="gauge-denom">/ 10</span>'
        '</div>'
        '</div>'
    )


def inject_custom_css() -> None:
    """Apply calm charcoal + soft blue styling and mobile-friendly responsive rules."""
    css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg: #0B0F14;
    --surface: #121821;
    --surface-subtle: rgba(255, 255, 255, 0.03);
    --border: rgba(190, 206, 224, 0.11);
    --text: #E7EBF0;
    --text-muted: #8E9AAB;
    --accent: #7BA7D9;
}

html, body, [class*="css"] {
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}

.stApp {
    background:
        radial-gradient(900px 420px at 14% -8%, rgba(123, 167, 217, 0.09), transparent 65%),
        radial-gradient(700px 360px at 88% -4%, rgba(94, 194, 155, 0.05), transparent 65%),
        var(--bg);
}

[data-testid="stDecoration"],
#MainMenu,
footer {
    display: none !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    height: 2rem;
}

.block-container {
    max-width: 1120px;
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
}

/* Header */
.app-header {
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
    padding-bottom: 1.15rem;
    margin-bottom: 1rem;
    border-bottom: 1px solid var(--border);
}

.app-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: var(--accent);
}

.app-title {
    margin: 0;
    font-size: 1.95rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    line-height: 1.18;
    color: var(--text);
}

.app-subtitle {
    margin: 0;
    font-size: 0.94rem;
    color: var(--text-muted);
    max-width: 68ch;
}

.preset-label {
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 0.45rem;
}

/* Preset & Reset buttons */
div[data-testid="stButton"] button {
    border-radius: 10px !important;
    border: 1px solid rgba(190, 206, 224, 0.14) !important;
    background: rgba(18, 24, 33, 0.85) !important;
    color: #D5DDE7 !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    padding: 0.45rem 0.75rem !important;
    min-height: 2.35rem !important;
    transition: border-color 0.15s ease, background-color 0.15s ease;
}

div[data-testid="stButton"] button:hover {
    border-color: rgba(123, 167, 217, 0.55) !important;
    background: rgba(123, 167, 217, 0.1) !important;
    color: #F8FAFC !important;
}

/* Card containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(18, 24, 33, 0.86);
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    padding: 0.35rem 0.4rem !important;
    box-shadow: 0 18px 42px -30px rgba(0, 0, 0, 0.85);
}

.card-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.55rem;
}

.card-label {
    font-size: 0.73rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--accent);
}

.card-step {
    font-size: 0.72rem;
    color: var(--text-muted);
    font-variant-numeric: tabular-nums;
}

.country-warning {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    margin-top: 0.25rem;
    padding: 0.38rem 0.7rem;
    border-radius: 8px;
    background: rgba(212, 180, 106, 0.11);
    border: 1px solid rgba(212, 180, 106, 0.3);
    color: #E3C884;
    font-size: 0.8rem;
    line-height: 1.35;
}

/* Input refinement */
div[data-testid="stWidgetLabel"] label p {
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    color: #CBD5E1 !important;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #0D1219 !important;
    border-color: rgba(190, 206, 224, 0.14) !important;
    border-radius: 10px !important;
}

div[data-testid="stSegmentedControl"] {
    width: 100%;
}

/* Result panel */
.result-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    margin-bottom: 0.4rem;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.01em;
}

.gauge-wrap {
    position: relative;
    max-width: 270px;
    margin: 0.35rem auto 0.25rem;
}

.gauge-svg {
    width: 100%;
    height: auto;
    display: block;
    overflow: visible;
}

.gauge-track {
    fill: none;
    stroke: rgba(190, 206, 224, 0.12);
    stroke-width: 13;
    stroke-linecap: round;
}

.gauge-fill {
    fill: none;
    stroke-width: 13;
    stroke-linecap: round;
    transition: stroke-dasharray 0.3s ease, stroke 0.3s ease;
}

.gauge-avg-tick {
    stroke: #E7EBF0;
    stroke-width: 2;
    stroke-linecap: round;
    opacity: 0.75;
}

.gauge-scale {
    fill: #6D798A;
    font-size: 10px;
    font-weight: 500;
    font-variant-numeric: tabular-nums;
}

.gauge-readout {
    position: absolute;
    left: 0;
    right: 0;
    bottom: 18px;
    text-align: center;
    line-height: 1;
}

.gauge-score {
    font-size: 2.45rem;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums;
}

.gauge-denom {
    font-size: 0.95rem;
    color: var(--text-muted);
    margin-left: 0.2rem;
}

.band-copy {
    font-size: 0.89rem;
    line-height: 1.55;
    color: #BAC5D3;
    margin: 0.35rem 0 1rem;
    text-align: center;
}

.stat-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.55rem;
    padding-top: 0.85rem;
    border-top: 1px solid var(--border);
}

.stat-cell {
    background: var(--surface-subtle);
    border: 1px solid rgba(190, 206, 224, 0.07);
    border-radius: 10px;
    padding: 0.55rem 0.65rem;
    text-align: center;
}

.stat-label {
    font-size: 0.71rem;
    color: var(--text-muted);
    margin-bottom: 0.2rem;
}

.stat-val {
    font-size: 0.96rem;
    font-weight: 600;
    color: var(--text);
    font-variant-numeric: tabular-nums;
}

/* What-if list */
.whatif-sub {
    font-size: 0.82rem;
    color: var(--text-muted);
    margin: -0.25rem 0 0.7rem;
}

.whatif-list {
    display: flex;
    flex-direction: column;
}

.whatif-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
    padding: 0.62rem 0.1rem;
    border-top: 1px solid rgba(190, 206, 224, 0.08);
    font-size: 0.88rem;
}

.whatif-item:first-child {
    border-top: none;
    padding-top: 0.15rem;
}

.whatif-name {
    color: #D5DDE7;
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    flex-wrap: wrap;
}

.top-impact-badge {
    font-size: 0.66rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 0.12rem 0.42rem;
    border-radius: 999px;
    background: rgba(123, 167, 217, 0.14);
    color: var(--accent);
    border: 1px solid rgba(123, 167, 217, 0.28);
}

.whatif-right {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    flex-shrink: 0;
    font-variant-numeric: tabular-nums;
}

.whatif-score {
    font-weight: 600;
    color: var(--text);
}

.whatif-delta {
    font-size: 0.79rem;
    font-weight: 600;
    padding: 0.14rem 0.48rem;
    border-radius: 999px;
}

.app-footer {
    margin-top: 1.5rem;
    padding-top: 1rem;
    border-top: 1px solid var(--border);
    text-align: center;
    font-size: 0.8rem;
    color: #7E8B9C;
    line-height: 1.5;
}

.mobile-score-bar {
    display: none;
}

/* Mobile responsiveness */
@media (max-width: 768px) {
    .mobile-score-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        padding: 0.65rem 0.9rem;
        margin: 0.35rem 0 0.75rem;
        border-radius: 12px;
        background: rgba(18, 24, 33, 0.92);
        border: 1px solid rgba(190, 206, 224, 0.14);
    }

    .mobile-score-left {
        display: flex;
        flex-direction: column;
        gap: 0.1rem;
    }

    .mobile-score-label {
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--accent);
    }

    .mobile-score-hint {
        font-size: 0.74rem;
        color: var(--text-muted);
    }

    .mobile-score-right {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        font-variant-numeric: tabular-nums;
    }

    .mobile-score-num {
        font-size: 1.25rem;
        font-weight: 700;
        color: var(--text);
    }
}

@media (max-width: 640px) {
    .block-container {
        padding-top: 0.9rem;
        padding-left: 0.85rem;
        padding-right: 0.85rem;
        padding-bottom: 2rem;
    }

    .app-title {
        font-size: 1.48rem;
    }

    .app-subtitle {
        font-size: 0.88rem;
    }

    .gauge-wrap {
        max-width: 225px;
    }

    .gauge-score {
        font-size: 2.1rem;
    }

    .stat-strip {
        gap: 0.4rem;
    }

    .stat-cell {
        padding: 0.48rem 0.35rem;
    }

    .stat-val {
        font-size: 0.88rem;
    }

    .whatif-item {
        font-size: 0.84rem;
    }
}
</style>
"""
    st.markdown(css, unsafe_allow_html=True)


def render_card_header(title: str, step: str = "") -> None:
    step_html = f'<span class="card-step">{step}</span>' if step else ""
    st.markdown(
        f'<div class="card-header"><span class="card-label">{title}</span>{step_html}</div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_custom_css()
    model = load_model()
    countries, mean_score, reference_scores, country_counts = load_dataset_context()
    init_session_state(countries)

    st.markdown(
        '<div class="app-header">'
        '<div class="app-eyebrow">✦ Wellness Signal · Student Analytics</div>'
        '<h1 class="app-title">Mental Health Score Predictor</h1>'
        '<p class="app-subtitle">'
        'Estimate a non-clinical wellness score from daily habits, digital usage, sleep, physical activity, and perceived stress.'
        '</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="preset-label">Quick Demo Presets</div>', unsafe_allow_html=True)
    p_cols = st.columns([1.3, 1.2, 1.2, 0.75], gap="small")
    for idx, (preset_name, preset_values) in enumerate(PRESETS.items()):
        with p_cols[idx]:
            st.button(
                preset_name,
                key=f"preset_{idx}",
                width="stretch",
                on_click=apply_input_state,
                args=(preset_values, countries),
            )
    with p_cols[3]:
        st.button(
            "↺ Reset",
            key="reset_defaults",
            width="stretch",
            on_click=apply_input_state,
            args=(DEFAULT_INPUTS, countries),
        )

    mobile_summary = st.empty()

    left_col, right_col = st.columns([1.18, 0.92], gap="large")

    with left_col:
        with st.container(border=True):
            render_card_header("Profile", "01 / 03")
            c1, c2, c3 = st.columns([0.85, 1.0, 1.45])
            with c1:
                age = st.number_input("Age", min_value=10, max_value=100, step=1, key="age")
            with c2:
                gender = st.selectbox("Gender", ["Male", "Female"], key="gender")
            with c3:
                country = st.selectbox(
                    "Country",
                    options=countries,
                    key="country",
                    help="110+ countries from the study dataset. Smaller groups map to 'Other' in the model.",
                )

            selected_count = country_counts.get(country, 0)
            if country != "Other" and 0 < selected_count < LOW_DATA_THRESHOLD:
                st.markdown(
                    f'<div class="country-warning">'
                    f'⚠ Limited data for this country ({selected_count} rows in dataset — grouped as "Other" in the model).'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        with st.container(border=True):
            render_card_header("Academic & Digital Habits", "02 / 03")
            d1, d2 = st.columns(2)
            with d1:
                academic_level = st.selectbox(
                    "Academic level", ACADEMIC_LEVELS, key="academic_level"
                )
            with d2:
                purpose_of_use = st.selectbox(
                    "Primary purpose", PURPOSES, key="purpose_of_use"
                )

            d3, d4 = st.columns(2)
            with d3:
                most_used_platform = st.selectbox(
                    "Most used platform", PLATFORMS, key="most_used_platform"
                )
            with d4:
                daily_unlocks = st.number_input(
                    "Daily phone unlocks",
                    min_value=0,
                    max_value=500,
                    step=5,
                    key="daily_unlocks",
                )

            avg_daily_usage_hours = st.slider(
                "Daily social media usage (hrs)",
                min_value=0.0,
                max_value=24.0,
                step=0.1,
                key="avg_daily_usage_hours",
            )

        with st.container(border=True):
            render_card_header("Lifestyle & Stress", "03 / 03")
            sleep_hours_per_night = st.slider(
                "Sleep per night (hrs)",
                min_value=0.0,
                max_value=24.0,
                step=0.1,
                key="sleep_hours_per_night",
            )

            l1, l2 = st.columns(2)
            with l1:
                study_hours = st.slider(
                    "Study hours / day", 0.0, 24.0, step=0.1, key="study_hours"
                )
            with l2:
                physical_activity_hours = st.slider(
                    "Physical activity (hrs)",
                    0.0,
                    24.0,
                    step=0.1,
                    key="physical_activity_hours",
                )

            stress_level = st.segmented_control(
                "Perceived stress level",
                options=STRESS_LEVELS,
                selection_mode="single",
                key="stress_level",
            )
            if not stress_level:
                stress_level = "Medium"

    feature_row = build_feature_row(
        age=int(age),
        gender=gender,
        country=country,
        academic_level=academic_level,
        most_used_platform=most_used_platform,
        purpose_of_use=purpose_of_use,
        avg_daily_usage_hours=float(avg_daily_usage_hours),
        daily_unlocks=int(daily_unlocks),
        study_hours=float(study_hours),
        physical_activity_hours=float(physical_activity_hours),
        sleep_hours_per_night=float(sleep_hours_per_night),
        stress_level=stress_level,
    )

    input_df = pd.DataFrame([feature_row])
    predicted_score = round(float(model.predict(input_df)[0]), 2)
    clamped_score = max(0.0, min(10.0, predicted_score))
    band_label, band_color, badge_bg, band_copy = band_details(clamped_score)
    diff_vs_avg = round(clamped_score - mean_score, 2)
    diff_color = "#5EC29B" if diff_vs_avg > 0 else ("#E08A79" if diff_vs_avg < 0 else "#E7EBF0")
    percentile = compute_percentile(clamped_score, reference_scores)
    percentile_str = f"{percentile}th" if percentile is not None else "—"

    mobile_summary.markdown(
        '<div class="mobile-score-bar">'
        '<div class="mobile-score-left">'
        '<span class="mobile-score-label">Live Signal</span>'
        '<span class="mobile-score-hint">Scroll down for gauge &amp; what-if scenarios</span>'
        '</div>'
        '<div class="mobile-score-right">'
        f'<span class="mobile-score-num">{clamped_score:.2f} / 10</span>'
        f'<span class="status-pill" style="color:{band_color};background:{badge_bg};'
        f'border:1px solid {band_color}44;">● {band_label}</span>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    with right_col:
        with st.container(border=True):
            st.markdown(
                '<div class="result-top">'
                '<span class="card-label" style="margin:0;">Wellness Signal</span>'
                f'<span class="status-pill" style="color:{band_color};background:{badge_bg};'
                f'border:1px solid {band_color}44;">● {band_label}</span>'
                '</div>',
                unsafe_allow_html=True,
            )

            st.markdown(
                build_gauge_svg(clamped_score, mean_score, band_color),
                unsafe_allow_html=True,
            )

            st.markdown(
                f'<p class="band-copy">{band_copy}</p>'
                '<div class="stat-strip">'
                '<div class="stat-cell">'
                '<div class="stat-label">Dataset Avg</div>'
                f'<div class="stat-val">{mean_score:.2f}</div>'
                '</div>'
                '<div class="stat-cell">'
                '<div class="stat-label">Vs. Average</div>'
                f'<div class="stat-val" style="color:{diff_color};">{diff_vs_avg:+.2f}</div>'
                '</div>'
                '<div class="stat-cell">'
                '<div class="stat-label">Percentile</div>'
                f'<div class="stat-val">{percentile_str}</div>'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            render_card_header("What-If Scenarios", "Sorted by impact")
            st.markdown(
                '<p class="whatif-sub">Single-habit adjustments simulated by the trained model, ranked by largest score change (tick = dataset avg).</p>',
                unsafe_allow_html=True,
            )
            scenarios = compute_what_if_scenarios(model, feature_row, clamped_score)
            if scenarios:
                rows_html = []
                for idx, (label, new_score, delta) in enumerate(scenarios):
                    if delta > 0:
                        d_color, d_bg = "#5EC29B", "rgba(94, 194, 155, 0.14)"
                    elif delta < 0:
                        d_color, d_bg = "#E08A79", "rgba(224, 138, 121, 0.14)"
                    else:
                        d_color, d_bg = "#8E9AAB", "rgba(142, 154, 171, 0.12)"

                    badge_html = (
                        '<span class="top-impact-badge">Top impact</span>'
                        if idx == 0 and abs(delta) > 0
                        else ""
                    )

                    rows_html.append(
                        '<div class="whatif-item">'
                        f'<span class="whatif-name">{label}{badge_html}</span>'
                        '<span class="whatif-right">'
                        f'<span class="whatif-score">{new_score:.2f}</span>'
                        f'<span class="whatif-delta" style="color:{d_color};background:{d_bg};">'
                        f'{delta:+.2f}</span>'
                        '</span>'
                        '</div>'
                    )
                st.markdown(
                    f'<div class="whatif-list">{"".join(rows_html)}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.info("Your habits are already at optimal benchmark levels for these scenarios.")

    st.markdown(
        '<div class="app-footer">'
        'Informational ML prediction only — not a medical or clinical diagnosis. Inputs are not stored.'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
