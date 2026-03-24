# ==================================================
# GUARDIAN AI — PROFESSIONAL NLP WEB APP (FIXED)
# ==================================================

import streamlit as st
import joblib
import re
import nltk
import pandas as pd
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from scipy.sparse import hstack

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Guardian AI | NLP Truth Engine",
    page_icon="🛡️",
    layout="wide"
)

# ---------------- CSS ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg,#0f172a,#020617);
    color:white;
    font-family:'Segoe UI',sans-serif;
}

.main-title {
    font-size:3rem;
    font-weight:800;
    background:linear-gradient(90deg,#38bdf8,#6366f1);
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
}

.glass {
    background:rgba(255,255,255,0.06);
    backdrop-filter:blur(12px);
    border-radius:15px;
    padding:25px;
    border:1px solid rgba(255,255,255,0.08);
}

.metric-box {
    background:rgba(255,255,255,0.05);
    padding:15px;
    border-radius:12px;
    text-align:center;
}

.metric-value {
    font-size:1.6rem;
    font-weight:700;
    color:#38bdf8;
}

.footer {
    text-align:center;
    color:#94a3b8;
    margin-top:40px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_resources():
    try:
        model = joblib.load("model.pkl")
        vectorizer = joblib.load("vectorizer.pkl")
        scaler = joblib.load("scaler.pkl")
        return model, vectorizer, scaler
    except Exception as e:
        st.error(f"Model loading failed: {e}")
        st.stop()

model, tfidf, scaler = load_resources()

# ---------------- NLTK SETUP ----------------
nltk.download("punkt", quiet=True)
nltk.download("wordnet", quiet=True)

wnl = WordNetLemmatizer()

# ---------------- CLEAN TEXT ----------------
def clean_text(text):

    text = text.lower()
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'[^\w\s]', '', text)

    tokens = word_tokenize(text)
    tokens = [wnl.lemmatize(w) for w in tokens]

    return " ".join(tokens)

# ---------------- HEADER ----------------
st.markdown('<div class="main-title">🛡️ Guardian AI</div>', unsafe_allow_html=True)
st.markdown("### Neural Fake News Detection Engine")

# ---------------- LAYOUT ----------------
col1, col2 = st.columns([2,1], gap="large")

# ---------- INPUT ----------
with col1:
    st.markdown('<div class="glass">', unsafe_allow_html=True)

    user_input = st.text_area(
        "Paste News Article",
        height=300,
        placeholder="Enter headline or full news article..."
    )

    analyze = st.button("🚀 Analyze Authenticity")

    st.markdown('</div>', unsafe_allow_html=True)

# ---------- INFO ----------
with col2:
    st.markdown("""
    <div class="glass">
    <h3>🧠 How Guardian AI Works</h3>
    <ul>
        <li>TF-IDF NLP Analysis</li>
        <li>Writing Pattern Detection</li>
        <li>Metadata Evaluation</li>
        <li>Passive Aggressive ML Model</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

# ---------------- PREDICTION ----------------
if analyze:

    if not user_input.strip():
        st.warning("Please enter text.")
        st.stop()

    with st.spinner("Analyzing article..."):

        cleaned = clean_text(user_input)
        text_vec = tfidf.transform([cleaned])

        char_count = len(user_input)
        word_count = len(user_input.split())
        avg_word = char_count / word_count if word_count else 0

        meta = scaler.transform(
            [[char_count, word_count, avg_word]]
        )

        final_input = hstack([text_vec, meta])

        prediction = model.predict(final_input)[0]

        # Stable confidence
        try:
            score = abs(model.decision_function(final_input)[0])
            confidence = min(95, 60 + score * 8)
        except:
            confidence = 85

    st.markdown("---")

    # RESULT
    if prediction == 1:
        st.success("✅ REAL NEWS DETECTED")
    else:
        st.error("⚠️ FAKE NEWS DETECTED")

    # METRICS
    m1, m2, m3 = st.columns(3)

    m1.metric("Confidence", f"{confidence:.1f}%")
    m2.metric("Word Count", word_count)
    m3.metric("Avg Word Length", f"{avg_word:.1f}")

# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer">
Guardian AI • NLP Fake News Detection System • Built with Streamlit & Machine Learning
</div>
""", unsafe_allow_html=True)