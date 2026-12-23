from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Disease Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# 2. PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATHS = [
    BASE_DIR / "disease_prediction_model.pkl",
    BASE_DIR / "models" / "disease_prediction_model.pkl",
]

HISTORY_FILE = BASE_DIR / "data" / "prediction_history.csv"

AUTHOR_NAME = "Ashish Dubey"
AUTHOR_EMAIL = "ashishdubey766488@gmail.com"

# =========================================================
# 3. CUSTOM CSS - UNCLIPPED BUTTONS, TITLE BADGE & BG
# =========================================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Soft mesh gradient app background */
.stApp {
    background:
        radial-gradient(at 0% 0%, rgba(99, 102, 241, 0.14) 0px, transparent 50%),
        radial-gradient(at 100% 0%, rgba(14, 165, 233, 0.12) 0px, transparent 45%),
        radial-gradient(at 50% 100%, rgba(167, 139, 250, 0.10) 0px, transparent 50%),
        #f8fafc;
}

.block-container {
    padding-top: 2.25rem;
    padding-bottom: 3rem;
    max-width: 1200px;
    overflow: visible !important;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 55%, #1e1b4b 100%);
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}

[data-testid="stSidebar"] * {
    color: #f1f5f9 !important;
}

[data-testid="stSidebar"] input {
    background-color: rgba(255, 255, 255, 0.08) !important;
    border: 1px solid rgba(255, 255, 255, 0.2) !important;
    border-radius: 10px !important;
    color: #ffffff !important;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255, 255, 255, 0.12);
}

/* Hero Banner - keep overflow visible so badge/glow is never clipped */
.hero {
    background: linear-gradient(135deg, #0f172a 0%, #312e81 55%, #4f46e5 100%);
    padding: 36px 40px;
    border-radius: 22px;
    color: white;
    margin: 8px 0 26px 0;
    box-shadow: 0 20px 40px rgba(49, 46, 129, 0.22);
    border: 1px solid rgba(255, 255, 255, 0.14);
    overflow: visible;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.28);
    color: #eef2ff;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 6px 14px;
    border-radius: 999px;
    margin-bottom: 14px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.25);
}

.hero h1 {
    color: #ffffff;
    font-size: 34px;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0 0 10px 0;
    line-height: 1.2;
}

.hero p {
    color: #e0e7ff;
    font-size: 16px;
    line-height: 1.6;
    max-width: 720px;
    margin: 0;
}

/* Titles */
.main-title {
    font-size: 32px;
    font-weight: 800;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #0f172a, #4338ca);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 4px;
    padding: 2px 0;
}

.subtitle {
    color: #64748b;
    font-size: 16px;
    font-weight: 500;
    margin-bottom: 24px;
}

.section-heading {
    color: #0f172a;
    font-size: 22px;
    font-weight: 700;
    letter-spacing: -0.01em;
    margin-top: 12px;
    margin-bottom: 14px;
    padding-bottom: 6px;
    border-bottom: 2px solid #e2e8f0;
}

/* Metric / Info Cards */
.info-card {
    background: rgba(255, 255, 255, 0.94);
    backdrop-filter: blur(8px);
    padding: 22px 24px;
    border-radius: 18px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.05);
    min-height: 118px;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.info-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 14px 28px rgba(67, 56, 202, 0.12);
    border-color: #c7d2fe;
}

.info-card h3 {
    color: #64748b;
    font-size: 13px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin: 0 0 8px 0;
}

.info-card h2 {
    color: #1e293b;
    font-size: 26px;
    font-weight: 800;
    margin: 0;
}

/* Result Card */
.result-card {
    background: linear-gradient(135deg, #eef2ff 0%, #f0f9ff 100%);
    border: 1px solid #c7d2fe;
    border-left: 6px solid #4f46e5;
    padding: 26px 28px;
    border-radius: 18px;
    box-shadow: 0 10px 24px rgba(79, 70, 229, 0.10);
    margin-top: 8px;
}

.result-card h2 {
    color: #312e81;
    font-size: 16px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin: 0 0 8px 0;
}

.result-card .result-value {
    color: #4338ca;
    font-size: 32px;
    font-weight: 800;
    margin: 0 0 8px 0;
}

.result-card p {
    color: #475569;
    font-size: 14px;
    margin: 0;
}

/* Prevent Streamlit wrappers from clipping button borders, shadows, or hover lift */
[data-testid="stButton"],
[data-testid="stFormSubmitButton"],
[data-testid="stDownloadButton"],
[data-testid="stElementContainer"]:has(button) {
    overflow: visible !important;
    padding: 6px 4px !important;
}

/* Unified Buttons (Standard, Form Submit & Download) */
[data-testid="stButton"] > button,
[data-testid="stFormSubmitButton"] > button,
[data-testid="stDownloadButton"] > button,
.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    background: linear-gradient(135deg, #4338ca 0%, #6366f1 100%) !important;
    color: #ffffff !important;
    border: 1px solid rgba(255, 255, 255, 0.22) !important;
    border-radius: 12px !important;
    padding: 12px 24px !important;
    min-height: 46px !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    letter-spacing: 0.01em !important;
    box-shadow: 0 6px 18px rgba(79, 70, 229, 0.28) !important;
    transition: transform 0.2s ease, box-shadow 0.2s ease, background 0.2s ease !important;
    margin: 2px 0 !important;
}

[data-testid="stButton"] > button:hover,
[data-testid="stFormSubmitButton"] > button:hover,
[data-testid="stDownloadButton"] > button:hover,
.stButton > button:hover,
.stFormSubmitButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(135deg, #312e81 0%, #4f46e5 100%) !important;
    color: #ffffff !important;
    border-color: rgba(255, 255, 255, 0.35) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 12px 24px rgba(79, 70, 229, 0.38) !important;
}

[data-testid="stButton"] > button:active,
[data-testid="stFormSubmitButton"] > button:active,
[data-testid="stDownloadButton"] > button:active,
.stButton > button:active,
.stFormSubmitButton > button:active,
.stDownloadButton > button:active {
    transform: translateY(0px) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    background: rgba(255, 255, 255, 0.75);
    padding: 8px;
    border-radius: 14px;
    border: 1px solid #e2e8f0;
    overflow: visible !important;
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: 600;
    color: #475569;
    border: none;
}

.stTabs [aria-selected="true"] {
    background: #4338ca !important;
    color: #ffffff !important;
}

/* Form container */
[data-testid="stForm"] {
    background: rgba(255, 255, 255, 0.94);
    border: 1px solid #e2e8f0;
    border-radius: 18px;
    padding: 26px 28px;
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.04);
    overflow: visible !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748b;
    padding: 24px 12px 10px 12px;
    font-size: 13px;
    line-height: 1.7;
}

.footer a {
    color: #4338ca;
    text-decoration: none;
    font-weight: 600;
}


/* Light theme readability fixes */
:root {
    color-scheme: light;
}

.stApp, .stApp p, .stApp label, .stApp [data-testid="stMarkdownContainer"] {
    color: #1e293b;
}

.stApp input, .stApp textarea, .stApp [data-baseweb="select"] > div,
.stApp [data-testid="stNumberInput"] input {
    background-color: #ffffff !important;
    color: #0f172a !important;
    border-color: #cbd5e1 !important;
}

.stApp input::placeholder, .stApp textarea::placeholder {
    color: #64748b !important;
    opacity: 1 !important;
}

.stApp [data-baseweb="select"] svg {
    fill: #334155 !important;
}

.stApp [data-testid="stAlert"] {
    color: #1e293b !important;
}

.watermark {
    position: fixed;
    right: 18px;
    bottom: 12px;
    z-index: 999999;
    color: rgba(67, 56, 202, 0.22);
    font-size: 18px;
    font-weight: 800;
    letter-spacing: 0.12em;
    text-transform: lowercase;
    pointer-events: none;
    user-select: none;
}

</style>
""",
    unsafe_allow_html=True,
)

# Visible project watermark
st.markdown('<div class="watermark">ashish</div>', unsafe_allow_html=True)

# =========================================================
# 4. LOAD TRAINED MODEL
# =========================================================


@st.cache_resource
def load_model():
    for path in MODEL_PATHS:
        if path.exists():
            bundle = joblib.load(path)
            if isinstance(bundle, dict) and "model" in bundle and "features" in bundle:
                return bundle, path
            raise ValueError(
                f"Model file at {path} must be a dict containing 'model' and 'features'."
            )
    return None, None


try:
    bundle, model_path = load_model()
except Exception as error:
    st.error(f"⚠️ Failed to load model bundle: {error}")
    st.stop()

# =========================================================
# 5. CHECK MODEL AVAILABILITY
# =========================================================

if bundle is None:
    st.error("⚠️ Trained model not found!")
    st.markdown(
        """
        Please place `disease_prediction_model.pkl` in one of the following locations:
        - Project root folder (`disease_prediction_model.pkl`)
        - `models/` subfolder (`models/disease_prediction_model.pkl`)
        """
    )
    st.stop()

model = bundle["model"]
FEATURES = list(bundle["features"])
ENCODER = bundle.get("encoder")
MODEL_NAME = bundle.get("model_name", "Machine Learning Model")

SYMPTOM_LABELS = {feature: feature.replace("_", " ").title() for feature in FEATURES}

# =========================================================
# 6. SESSION STATE
# =========================================================

st.session_state.setdefault("username", "")
st.session_state.setdefault("latest_prediction", None)
st.session_state.setdefault("latest_scores", {})
st.session_state.setdefault("latest_symptoms", [])

# =========================================================
# 7. SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown(
        "<h1 style='text-align:center; margin-bottom:2px;'>🩺 HealthAI</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='text-align:center; opacity:0.8; font-size:14px;'>Disease Prediction Dashboard</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown("### 👤 User Profile")
    username_input = st.text_input(
        "Enter Your Name",
        value=st.session_state.username,
        placeholder="Your name",
    )

    if st.button("Update Profile", use_container_width=True):
        if username_input.strip():
            st.session_state.username = username_input.strip()
            st.success("Profile updated!")
            st.rerun()
        else:
            st.warning("Please enter your name.")

    if st.session_state.username:
        st.success(f"Welcome, {st.session_state.username}!")

    st.divider()
    st.markdown("### 🤖 Model Information")
    st.write(f"**Algorithm:** {MODEL_NAME}")
    st.write(f"**Total Symptoms:** {len(FEATURES)}")
    st.write("**Framework:** Scikit-learn")
    st.write("**Interface:** Streamlit")
    st.divider()

    st.markdown("### ✍️ Author")
    st.write(f"**Name:** {AUTHOR_NAME}")
    st.write(f"**Contact:** {AUTHOR_EMAIL}")
    # =========================================================
# 8. MAIN HEADER
# =========================================================

st.markdown(
    """
<div class="hero">
        <h1>🩺 AI-Based Disease Prediction System</h1>
    <p>
        • Intelligent symptom analysis powered by Machine Learning.
        Select symptoms below to explore the model's output in an interactive dashboard.
    </p>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">Welcome to HealthAI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Your interactive Machine Learning demonstration dashboard</div>',
    unsafe_allow_html=True,
)

# =========================================================
# 9. DASHBOARD METRICS
# =========================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        """
    <div class="info-card">
        <h3>🧠 Machine Learning</h3>
        <h2>AI Powered</h2>
    </div>
    """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        f"""
    <div class="info-card">
        <h3>🔍 Available Features</h3>
        <h2>{len(FEATURES)} Symptoms</h2>
    </div>
    """,
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        """
    <div class="info-card">
        <h3>⚡ Prediction Engine</h3>
        <h2>Real Time</h2>
    </div>
    """,
        unsafe_allow_html=True,
    )

st.write("")

# =========================================================
# 10. PREDICTION FUNCTION
# =========================================================


def _decode_labels(raw_labels):
    if ENCODER is not None and hasattr(ENCODER, "inverse_transform"):
        try:
            numeric = [int(x) for x in raw_labels]
            return [str(x) for x in ENCODER.inverse_transform(numeric)]
        except (ValueError, TypeError):
            pass
    return [str(x) for x in raw_labels]


def predict_output(selected_symptoms):
    selected_set = set(selected_symptoms)
    input_df = pd.DataFrame(
        [[int(feature in selected_set) for feature in FEATURES]],
        columns=FEATURES,
        dtype=int,
    )

    predicted_value = model.predict(input_df)[0]
    predicted_label = _decode_labels([predicted_value])[0]

    scores = {}
    if hasattr(model, "predict_proba") and hasattr(model, "classes_"):
        probabilities = model.predict_proba(input_df)[0]
        labels = _decode_labels(model.classes_)
        scores = {label: float(score) for label, score in zip(labels, probabilities)}

    return predicted_label, scores


# =========================================================
# 11. DASHBOARD TABS
# =========================================================

tab1, tab2, tab3 = st.tabs(
    ["🔍 Disease Prediction", "📜 Prediction History", "ℹ️ About Project"]
)

# =========================================================
# TAB 1 - DISEASE PREDICTION
# =========================================================

with tab1:
    st.markdown('<div class="section-heading">🔍 Symptom Analysis</div>', unsafe_allow_html=True)
    st.write("Select the symptoms from the list below to generate a demonstration prediction.")

    with st.form("prediction_form"):
        selected_symptoms = st.multiselect(
            "Select Your Symptoms",
            options=FEATURES,
            format_func=lambda x: SYMPTOM_LABELS[x],
            placeholder="Search and select symptoms...",
        )
        st.caption("You can select multiple symptoms.")
        predict_button = st.form_submit_button("🚀 Predict Now", use_container_width=True)

    if predict_button:
        if not st.session_state.username:
            st.warning("Please enter your name in the sidebar first.")
        elif not selected_symptoms:
            st.warning("Please select at least one symptom.")
        else:
            try:
                prediction, scores = predict_output(selected_symptoms)

                st.session_state.latest_prediction = prediction
                st.session_state.latest_scores = scores
                st.session_state.latest_symptoms = list(selected_symptoms)

                history_record = {
                    "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Username": st.session_state.username,
                    "Selected Symptoms": ", ".join(SYMPTOM_LABELS[s] for s in selected_symptoms),
                    "Model Output": prediction,
                }
                history_df = pd.DataFrame([history_record])

                file_exists_and_nonempty = HISTORY_FILE.exists() and HISTORY_FILE.stat().st_size > 0
                history_df.to_csv(
                    HISTORY_FILE,
                    mode="a" if file_exists_and_nonempty else "w",
                    header=not file_exists_and_nonempty,
                    index=False,
                )

                st.success("Prediction completed successfully!")
            except Exception as error:
                st.error(f"Prediction failed: {error}")

    if st.session_state.latest_prediction is not None:
        st.divider()
        st.markdown('<div class="section-heading">📊 Prediction Result</div>', unsafe_allow_html=True)

        result_col1, result_col2 = st.columns([2, 1])

        with result_col1:
            st.markdown(
                f"""
            <div class="result-card">
                <h2>🧠 Model Output</h2>
                <div class="result-value">{st.session_state.latest_prediction}</div>
                <p>
                    This is the demonstration label generated
                    by the trained Machine Learning model.
                </p>
            </div>
            """,
                unsafe_allow_html=True,
            )

        with result_col2:
            st.markdown(
                f"""
            <div class="info-card">
                <h3>🔍 Selected Symptoms</h3>
                <h2>{len(st.session_state.latest_symptoms)}</h2>
            </div>
            """,
                unsafe_allow_html=True,
            )

        st.write("")
        st.markdown("### Selected Symptoms")
        for symptom in st.session_state.latest_symptoms:
            st.markdown(f"- {SYMPTOM_LABELS.get(symptom, symptom)}")

        if st.session_state.latest_scores:
            st.divider()
            st.markdown("### 📈 Model Score Analysis")
            st.caption(
                "Scores are model outputs for synthetic teaching labels, "
                "not calibrated medical probabilities."
            )

            sorted_scores = sorted(
                st.session_state.latest_scores.items(),
                key=lambda x: x[1],
                reverse=True,
            )

            for label, score in sorted_scores[:10]:
                score_col1, score_col2 = st.columns([3, 1])
                with score_col1:
                    st.write(f"**{label}**")
                    st.progress(min(max(float(score), 0.0), 1.0))
                with score_col2:
                    st.write(f"**{score * 100:.2f}%**")

        if st.button("🔄 Clear Current Result"):
            st.session_state.latest_prediction = None
            st.session_state.latest_scores = {}
            st.session_state.latest_symptoms = []
            st.rerun()

# =========================================================
# TAB 2 - PREDICTION HISTORY
# =========================================================

with tab2:
    st.markdown('<div class="section-heading">📜 Prediction History</div>', unsafe_allow_html=True)
    st.write("View previously generated model outputs.")

    if HISTORY_FILE.exists() and HISTORY_FILE.stat().st_size > 0:
        try:
            history = pd.read_csv(HISTORY_FILE)

            if st.session_state.username and "Username" in history.columns:
                user_history = history[
                    history["Username"].astype(str) == st.session_state.username
                ]
            else:
                user_history = pd.DataFrame()

            if not user_history.empty:
                st.metric("Total Predictions", len(user_history))
                st.dataframe(user_history.iloc[::-1], use_container_width=True, hide_index=True)

                csv_data = user_history.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download My History",
                    data=csv_data,
                    file_name="my_prediction_history.csv",
                    mime="text/csv",
                )
            else:
                st.info("No prediction history available for this user.")
        except Exception as error:
            st.error(f"Unable to read history: {error}")
    else:
        st.info("No history available. Generate a prediction first.")

# =========================================================
# TAB 3 - ABOUT PROJECT
# =========================================================

with tab3:
    st.markdown('<div class="section-heading">ℹ️ About This Project</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
### 🩺 AI-Based Disease Prediction System

This project demonstrates how Machine Learning can analyze
symptom patterns and generate an output using a trained model.

### ✍️ Author & Contact
- **Author:** {AUTHOR_NAME}
- **Email:** {AUTHOR_EMAIL}

### 🎯 Project Objectives
- Develop a Machine Learning-based prediction application.
- Allow users to select multiple symptoms.
- Generate model outputs using a trained classifier.
- Display model scores where available.
- Maintain prediction history.

### 🤖 Algorithms Used
1. Decision Tree
2. Random Forest
3. Gaussian Naive Bayes

### 💻 Technologies Used
| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Joblib | Model saving and loading |
| Streamlit | Web application |

### ⚙️ Working Process
**Step 1:** User selects symptoms.  
**Step 2:** Application converts symptoms into binary features.  
**Step 3:** Trained Machine Learning model processes the input.  
**Step 4:** Application displays the model's output.  
**Step 5:** Prediction information is saved in history.
"""
    )

# =========================================================
# 12. MEDICAL DISCLAIMER AND FOOTER
# =========================================================

st.divider()
st.markdown(
    f"""
<div class="footer">
    <b>HealthAI | AI-Based Disease Prediction System</b><br>
    Author: {AUTHOR_NAME} | Contact: <a href="mailto:{AUTHOR_EMAIL}">{AUTHOR_EMAIL}</a><br>
    Developed using Python, Machine Learning and Streamlit.<br>
    © 2026 Educational Project
</div>
""",
    unsafe_allow_html=True,
)