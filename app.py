# app.py - Twitter Sentiment Analysis using Transformers (fallback to local model)
"""
Requirements (install once):
pip install --upgrade transformers torch streamlit tweepy nltk
"""

import os
import re
import time
import pickle
import streamlit as st
import tweepy
import nltk
from nltk.corpus import stopwords
import pandas as pd

# ----------------- CONFIG -----------------
TWEETS_CACHE_TTL = 600  # cache tweets for 10 minutes
MODEL_FILE = "model.pkl"         # fallback: local sklearn model (optional)
VECTORIZER_FILE = "vectorizer.pkl"  # fallback vectorizer (optional)

# ----------------- Try transformer pipeline -----------------
USE_TRANSFORMER = False
sentiment_pipeline = None
device = -1
try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    import torch

    device = 0 if torch.cuda.is_available() else -1
    # default model (small and accurate for sentiment)
    MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
    with st.spinner("Loading transformer model (may take a few seconds the first run)..."):
        sentiment_pipeline = pipeline("sentiment-analysis", model=MODEL_NAME, device=device)
    USE_TRANSFORMER = True
except Exception as e:
    # transformer not available — we'll fall back to local model if present
    USE_TRANSFORMER = False
    sentiment_pipeline = None
    # We'll report this to the UI later

# ----------------- CACHES / LOADERS for fallback -----------------
@st.cache_resource
def load_stopwords():
    nltk.download("stopwords", quiet=True)
    return set(stopwords.words("english"))

@st.cache_resource
def load_local_model():
    """Load local sklearn model + vectorizer if available (fallback)."""
    model = None
    vectorizer = None
    try:
        with open(MODEL_FILE, "rb") as f:
            model = pickle.load(f)
        with open(VECTORIZER_FILE, "rb") as f:
            vectorizer = pickle.load(f)
    except Exception:
        model = None
        vectorizer = None
    return model, vectorizer

# ----------------- Helper functions -----------------
def clean_text_basic(text: str) -> str:
    # basic cleaning used only for fallback local model (transformers handle raw text directly)
    text = re.sub(r"n\'t\b", " not", text, flags=re.IGNORECASE)
    text = re.sub("[^a-zA-Z ]", " ", text)
    return " ".join(text.lower().split())

def predict_with_transformer(texts):
    """
    texts: single string or list of strings
    returns list of labels ("POSITIVE"/"NEGATIVE") and scores
    """
    if isinstance(texts, str):
        texts = [texts]
    # pipeline accepts list
    results = sentiment_pipeline(texts, truncation=True)
    # each result: {'label': 'POSITIVE'/'NEGATIVE', 'score': 0.xx}
    labels = [r["label"] for r in results]
    scores = [r["score"] for r in results]
    return labels, scores

def predict_with_local_model(texts, model, vectorizer):
    """
    texts: list of raw strings
    returns list of 'Positive'/'Negative'
    """
    cleaned = [clean_text_basic(t) for t in texts]
    X = vectorizer.transform(cleaned)
    preds = model.predict(X)
    return ["Positive" if int(p)==1 else "Negative" for p in preds]

def create_card_html(text, sentiment, score=None):
    color = "#2ecc71" if sentiment in ("POSITIVE", "Positive") else "#e74c3c"
    score_text = f" ({score:.2f})" if score is not None else ""
    html = f"""
    <div style="background:{color}; padding:12px; border-radius:8px; margin-bottom:10px;">
      <strong style="color: white;">{sentiment}{score_text}</strong>
      <p style="color: white; margin:6px 0 0 0;">{text}</p>
    </div>
    """
    return html

# ----------------- TWITTER API (safe) -----------------
@st.cache_data(ttl=TWEETS_CACHE_TTL)
def fetch_tweets_via_api(username: str, limit: int = 5):
    start = time.time()
    username = username.lstrip("@").strip()
    bearer = os.getenv("TWITTER_BEARER_TOKEN")
    if not bearer:
        return [], "no_token", time.time() - start
    try:
        client = tweepy.Client(bearer_token=bearer, wait_on_rate_limit=False)
        user_resp = client.get_user(username=username)
        if not user_resp or not user_resp.data:
            return [], "api_no_user", time.time() - start
        user_id = user_resp.data.id
        max_results = min(max(5, limit), 100)
        tweets_resp = client.get_users_tweets(id=user_id, max_results=max_results, tweet_fields=["created_at","text"])
        if not tweets_resp or not tweets_resp.data:
            return [], "api_no_tweets", time.time() - start
        tweets = [t.text for t in tweets_resp.data][:limit]
        return tweets, "api", time.time() - start
    except tweepy.errors.TooManyRequests:
        return [], "rate_limited", time.time() - start
    except Exception as e:
        print("Twitter API error:", e)
        return [], "api_error", time.time() - start

# ----------------- STREAMLIT UI -----------------
def main():
    st.set_page_config(page_title="Twitter Sentiment (Transformer)", layout="centered")
    st.title("Sentiment Analysis")

    # Show model status
    
    stop_words = load_stopwords()
    local_model, local_vectorizer = load_local_model()

    

    mode = st.selectbox("Choose input method", ["Input text", "Get tweets from user"])

    # ---------------- Input text path ----------------
    if mode == "Input text":
        text = st.text_area("Enter text to analyze sentiment", height=160, placeholder="Type or paste text here...")
        if st.button("Analyze"):
            if not text.strip():
                st.warning("Please enter text.")
            else:
                if USE_TRANSFORMER:
                    labels, scores = predict_with_transformer([text])
                    label = labels[0]
                    score = scores[0]
                    st.markdown(create_card_html(text, label, score), unsafe_allow_html=True)
                elif local_model and local_vectorizer:
                    pred = predict_with_local_model([text], local_model, local_vectorizer)[0]
                    st.markdown(create_card_html(text, pred), unsafe_allow_html=True)
                else:
                    st.error("No model is available. Install transformers & torch or provide model.pkl and vectorizer.pkl.")
                    st.info("Install command: pip install transformers torch")

    # ---------------- Tweets path ----------------
    else:
        username = st.text_input("Twitter username (with or without @)")
        count = st.number_input("How many recent tweets to fetch", min_value=1, max_value=50, value=5, step=1)
        if st.button("Fetch Tweets"):
            if not username.strip():
                st.warning("Enter a username.")
            else:
                with st.spinner("Fetching tweets..."):
                    tweets, source, elapsed = fetch_tweets_via_api(username, limit=int(count))
                if source == "api":
                    st.success(f"Fetched {len(tweets)} tweets in {elapsed:.2f}s.")
                elif source == "no_token":
                    st.error("No TWITTER_BEARER_TOKEN found. Set it in your environment and restart VS Code/terminal.")
                elif source == "rate_limited":
                    st.error("Rate limit reached. Try later.")
                elif source == "api_no_user":
                    st.info("No such user.")
                elif source == "api_no_tweets":
                    st.info("No tweets returned.")
                else:
                    st.error("Twitter API error (see terminal).")

                if tweets:
                    # Predict in batch
                    if USE_TRANSFORMER:
                        labels, scores = predict_with_transformer(tweets)
                        for t, lab, sc in zip(tweets, labels, scores):
                            st.markdown(create_card_html(t, lab, sc), unsafe_allow_html=True)
                    elif local_model and local_vectorizer:
                        preds = predict_with_local_model(tweets, local_model, local_vectorizer)
                        for t, p in zip(tweets, preds):
                            st.markdown(create_card_html(t, p), unsafe_allow_html=True)
                    else:
                        st.error("No model available to predict. Install transformers or provide local model files.")

                    # CSV download option
                    try:
                        df = pd.DataFrame({"tweet": tweets, "label": labels if USE_TRANSFORMER else preds})
                        csv = df.to_csv(index=False).encode("utf-8")
                        st.download_button("Download CSV", data=csv, file_name=f"{username}_tweets.csv", mime="text/csv")
                    except Exception:
                        pass

    st.markdown("---")
    st.caption("Transformer model (distilbert) is recommended — it understands negation and context. If not installed, install transformers + torch or provide local sklearn model files.")

if __name__ == "__main__":
    main()
