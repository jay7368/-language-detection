from pathlib import Path

import joblib
import streamlit as st

from src.preprocess import clean_text

MODEL_FILE = Path(__file__).resolve().parent / "models" / "language_detection_model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


st.set_page_config(page_title="Language Detector", page_icon="🌐")
st.title("🌐 Language Detector")

if not MODEL_FILE.exists():
    st.error("Model not found. Run: python src/clean.py, then python src/train.py")
    st.stop()

model = load_model()
st.caption("Supports: " + ", ".join(model.classes_))
text = st.text_area("Enter text", height=150)

if st.button("Detect language", type="primary"):
    cleaned = clean_text(text)
    if not cleaned:
        st.warning("Please enter some words.")
    else:
        probs = model.predict_proba([cleaned])[0]
        top = sorted(zip(model.classes_, probs), key=lambda p: p[1], reverse=True)[:3]
        st.success(f"Detected language: **{top[0][0]}**")
        for language, prob in top:
            st.progress(float(prob), text=f"{language}: {prob:.1%}")
