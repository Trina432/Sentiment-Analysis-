import numpy as np
import tensorflow as tf
import streamlit as st
import re
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model

word_index = imdb.get_word_index()

model = load_model('sentiment_classifier.keras')

def preprocess_text(text):
    text = re.sub(r"[^\w\s]", "", text.lower())
    words = text.split()
    encoded_review = [word_index.get(word, 2) + 3 for word in words]
    padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
    return padded_review

st.title("🎬 IMDB Sentiment Analysis")

# Text area
user_input = st.text_area(
    "Enter a movie review",
    value=st.session_state.get("review", "")
)

# Classify button
if st.button("Analyze Review"):
    if user_input.strip() == "":
        st.warning("Please enter a review first.")
    else:
        processed = preprocess_text(user_input)

        with st.spinner("Analyzing review..."):
            prediction = model.predict(processed)

        score = prediction[0][0]
        sentiment = "Positive" if score > 0.5 else "Negative"

        if sentiment == "Positive":
            st.success(f"Positive Review ({score:.3f})")
        else:
            st.error(f"Negative Review ({score:.3f})")


# Sample Reviews Section
st.subheader("Try Sample Reviews ")

review1 = "This movie was amazing. The acting and story were fantastic."
review2 = "Worst movie ever. Completely boring and a waste of time."
review3 = "The film had beautiful visuals but the story was very weak."
review4 = "An outstanding performance by the lead actor. Loved the movie."

if st.button(review1):
    st.session_state.review = review1

if st.button(review2):
    st.session_state.review = review2

if st.button(review3):
    st.session_state.review = review3

if st.button(review4):
    st.session_state.review = review4