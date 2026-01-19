import streamlit as st
import joblib
import numpy as np

# -------------------------------
# Load trained models + vectorizer + mapping
# -------------------------------
model = joblib.load("nlp_model.joblib")          # Naive Bayes (or whichever you want as default)
vectorizer = joblib.load("vectorizer.joblib")
emotion_numbers = joblib.load("emotion_numbers.joblib")

# Reverse mapping: number → text
emotion_labels = {v: k for k, v in emotion_numbers.items()}

# -------------------------------
# Streamlit Page Config
# -------------------------------
st.set_page_config(
    page_title="Emotion Classifier",
    page_icon="🎭",
    layout="centered"
)

# -------------------------------
# Title + Description
# -------------------------------
st.title("🎭 Emotion Detection App")
st.markdown("""
Welcome to the **NLP Emotion Classifier**!  
Type any sentence and I’ll predict the underlying emotion using your trained model.
""")

# -------------------------------
# Sidebar for Options
# -------------------------------
st.sidebar.header("⚙️ Settings")
show_probs = st.sidebar.checkbox("Show prediction probabilities", value=True)

# -------------------------------
# User Input
# -------------------------------
user_input = st.text_area("✍️ Enter your text here:", "")

# -------------------------------
# Prediction
# -------------------------------
if st.button("🔮 Predict Emotion"):
    if user_input.strip() != "":
        # Transform input
        X = vectorizer.transform([user_input])
        pred_num = model.predict(X)[0]              # numeric prediction
        pred_label = emotion_labels[pred_num]       # convert to text label
        probs = model.predict_proba(X)[0]

        # Emoji mapping for fun UI
        emoji_map = {
            "joy": "😊",
            "sadness": "😢",
            "anger": "😡",
            "fear": "😱",
            "surprise": "😲",
            "love": "❤️"
        }

        # Show prediction
        st.success(f"Predicted Emotion: **{pred_label}** {emoji_map.get(pred_label, '')}")

        # Show probability distribution
        if show_probs:
            st.subheader("📊 Prediction Probabilities")
            prob_dict = dict(zip([emotion_labels[i] for i in model.classes_], probs))
            st.bar_chart(prob_dict)

    else:
        st.warning("Please enter some text before predicting.")

