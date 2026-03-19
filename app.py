import streamlit as st
import pickle
import re

# ---------- Force Light Theme ----------
st.set_page_config(page_title="Movie Sentiment", page_icon="🎬", layout="centered")

# Custom CSS for light UI
st.markdown("""
    <style>
    body {
        background-color: #ffffff;
        color: #000000;
    }
    .stApp {
        background-color: #ffffff;
    }
    </style>
""", unsafe_allow_html=True)

# ---------- Load Model ----------
model = pickle.load(open("naive_bayes_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ---------- Preprocessing ----------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text

# ---------- UI ----------
st.markdown("<h1 style='text-align: center; color: black;'>🎬 Movie Review Sentiment Analysis</h1>", unsafe_allow_html=True)

st.write("### ✍️ Enter your movie review below:")

review = st.text_area("", height=150)

# ---------- Button ----------
if st.button("🔍 Predict Sentiment"):

    if review.strip() == "":
        st.warning("⚠️ Please enter a review")
    
    else:
        cleaned = clean_text(review)
        review_vector = vectorizer.transform([cleaned])
        
        prediction = model.predict(review_vector)[0]

        st.write("---")

        # ---------- Result Display ----------
        if prediction == "positive":
            st.success("🎉 Positive Review 😊")
        else:
            st.error("💔 Negative Review 😞")

# ---------- Footer ----------
st.write("---")
st.markdown("<p style='text-align: center;'>Made by Yash Rahane</p>", unsafe_allow_html=True)