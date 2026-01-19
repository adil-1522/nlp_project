# 🎭 Emotion Classifier NLP Project

This project is a simple **NLP Emotion Detection App** built with Python, scikit-learn, and Streamlit.  
It predicts the underlying emotion in a sentence and displays the result with emojis and probability charts.

---

## 🚀 Features
- Classifies text into emotions: **joy, sadness, anger, fear, surprise, love**
- Interactive **Streamlit UI** with emoji support 🎭
- Probability chart showing confidence scores for each emotion
- Multiple models saved (`Naive Bayes`, `Logistic Regression`) for experimentation
- Easy deployment on **Streamlit Cloud**

---

## 📂 Project Structure
nlp_project/
│── app.py                   # Streamlit frontend
│── nlp_model.joblib        # Trained Naive Bayes model
│── logistic_model.joblib   # Logistic Regression model
│── vectorizer.joblib        # Bag-of-Words / TF-IDF vectorizer
│── emotion_numbers.joblib  # Label mapping dictionary
│── requirements.txt         # Dependencies
│── README.md                # Project documentation


---

## ▶️ Run Locally
Clone the repository and install dependencies:
```bash
git clone https://github.com/adil-1522/nlp_project.git
cd nlp_project
pip install -r requirements.txt


python -m streamlit run app.py


✍️ Example Predictions
“I am feeling very happy today because I got good news.” → joy 😊

“I miss my friends and feel lonely tonight.” → sadness 😢

“I can’t believe they treated me so unfairly!” → anger 😡