import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix

# ✅ Load trained model & vectorizer
st.write("🔄 Loading model and vectorizer...")
try:
    vectorizer = joblib.load("tfidf_vectorizer.pkl")  # Load TF-IDF vectorizer
    model = joblib.load("sgd_logistic.pkl")           # Load trained ML model
    st.success("✅ Model and vectorizer loaded successfully!")
except Exception as e:
    st.error(f"❌ Error loading model/vectorizer: {e}")
    st.stop()

# ✅ App title
st.title("Sentiment Analysis 💬🔍")
st.write("Enter a tweet below to analyze its sentiment (Positive, Negative).")

# ✅ Text input for user
user_input = st.text_area("✍️ Enter Tweet:", "")

# ✅ Function to predict sentiment
def predict_sentiment(text):
    """Predicts the sentiment of the given text."""
    if not text.strip():
        return "⚠️ No input provided"

    try:
        # Convert text to TF-IDF features
        input_vectorized = vectorizer.transform([text])
        
        # Predict sentiment (0 = Negative, 1 = Neutral, 2 = Positive)
        prediction = model.predict(input_vectorized)[0]
        
        if prediction == 2:
            return "😊 Positive"
        elif prediction == 1:
            return "😐 Neutral"
        else:
            return "😞 Negative"
    
    except Exception as e:
        return f"❌ Error in prediction: {e}"

# ✅ Predict button
if st.button("🔍 Analyze Sentiment"):
    sentiment_result = predict_sentiment(user_input)
    st.subheader(f"**Sentiment:** {sentiment_result}")

# ✅ Load test dataset (for model evaluation)
st.sidebar.title("📊 Model Performance")
if st.sidebar.button("📌 Show Performance Metrics"):
    try:
        # Load test dataset
        df_test = pd.read_csv("test_data.csv")  # Replace with your test dataset
        X_test = df_test["text"]
        y_test = df_test["target"]

        # Transform test data
        X_test_tfidf = vectorizer.transform(X_test)

        # Predictions
        y_pred = model.predict(X_test_tfidf)

        # Accuracy
        accuracy = accuracy_score(y_test, y_pred)
        st.sidebar.write(f"✅ **Model Accuracy:** {accuracy:.4f}")

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(4, 3))
        sns.heatmap(cm, annot=True, fmt="d", cmap="coolwarm", xticklabels=["Negative", "Neutral", "Positive"], yticklabels=["Negative", "Neutral", "Positive"])
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        st.sidebar.pyplot(fig)

    except Exception as e:
        st.sidebar.error(f"❌ Error loading test data: {e}")
