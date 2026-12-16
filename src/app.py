import json
import tempfile
from pathlib import Path
import streamlit as st
from src.agent import AnimalRecognitionAgent

st.set_page_config(page_title="Animal Pattern Recognition", page_icon="🐾", layout="centered")
st.title("Animal Pattern Recognition Agent")
st.caption("Traditional Pattern Recognition: preprocessing → features → classifier → decision")
model_path = st.sidebar.text_input("Model path", "models/animal_agent_transfer.joblib")
threshold = st.sidebar.slider("Confidence threshold", 0.0, 1.0, 0.60, 0.05)
if not Path(model_path).exists():
    st.info("Train a model first, then provide its path here.")
else:
    agent = AnimalRecognitionAgent(); agent.load(model_path); agent.config.confidence_threshold = threshold
    st.write(f"**Classifier:** `{agent.config.model_name}`  |  **Features:** `{agent.config.feature_mode}`")
    uploaded = st.file_uploader("Upload an animal image", type=["jpg", "jpeg", "png", "webp"])
    if uploaded:
        suffix = Path(uploaded.name).suffix.lower() or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary_file:
            temporary_file.write(uploaded.getbuffer())
            temporary = Path(temporary_file.name)
        st.image(uploaded, caption="Input image", use_container_width=True)
        result = agent.predict(str(temporary)); st.subheader(f"Prediction: {result['predicted_class']}")
        st.metric("Confidence", f"{result['confidence']:.1%}"); st.write(f"Decision status: **{result['decision_status']}**")
        st.bar_chart({item["class"]: item["probability"] for item in result["top_k_predictions"]})
        st.json(result)
    if agent.training_summary:
        st.subheader("Cross-validation comparison")
        st.dataframe(agent.training_summary, use_container_width=True)
