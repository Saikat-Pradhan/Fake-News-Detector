from statistics import mean
import streamlit as st
import pandas as pd
import pickle as pkl
import re

# ==============================
# Load Models
# ==============================

with open('LogisticRegression.pkl', 'rb') as f:
    LR = pkl.load(f)

with open('DecisionTreeClassifier.pkl', 'rb') as f:
    DT = pkl.load(f)

with open('GradientBoostingClassifier.pkl', 'rb') as f:
    GB = pkl.load(f)

# Load SAME Vectorizer used in training
with open('TfidfVectorizer.pkl', 'rb') as f:
    vectorization = pkl.load(f)


# ==============================
# Streamlit UI
# ==============================

st.title("Fake News Detection System")
st.write("Enter news text below to check whether it is **Real or Fake**.")

news_text = st.text_area("Enter News Text")

# ==============================
# Text Cleaning Function
# ==============================

def wordopt(text):

    text = text.lower()

    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)

    # Remove digits
    text = re.sub(r'\d', '', text)

    # Remove new lines
    text = re.sub(r'\n', ' ', text)

    return text


# ==============================
# Prediction Function
# ==============================

def manual_testing(news):

    testing_news = {"text": [news]}
    new_def_test = pd.DataFrame(testing_news)

    # Clean text
    new_def_test["text"] = new_def_test["text"].apply(wordopt)

    new_x_test = new_def_test["text"]

    # IMPORTANT: ONLY TRANSFORM
    new_xv_test = vectorization.transform(new_x_test)

    # Model Predictions
    pred_LR = LR.predict(new_xv_test)
    pred_DT = DT.predict(new_xv_test)
    pred_GB = GB.predict(new_xv_test)

    # ==========================
    # Max Voting Ensemble
    # ==========================

    total_point = (
        pred_LR[0] +
        pred_DT[0] +
        pred_GB[0]
    )

    # Get probabilities from each model
    prob_LR = LR.predict_proba(new_xv_test)[0]
    prob_DT = DT.predict_proba(new_xv_test)[0]
    prob_GB = GB.predict_proba(new_xv_test)[0]

    # Take the average probability across models
    avg_prob_fake = mean([prob_LR[0], prob_DT[0], prob_GB[0]])
    avg_prob_real = mean([prob_LR[1], prob_DT[1], prob_GB[1]])

    # Final prediction by majority vote
    total_point = pred_LR[0] + pred_DT[0] + pred_GB[0]

    if total_point >= 2:
        st.success("This News is REAL")
        st.write(f"Confidence: {avg_prob_real * 100:.2f}%")
    else:
        st.error("This News is FAKE")
        st.write(f"Confidence: {avg_prob_fake * 100:.2f}%")


# ==============================
# Button Action
# ==============================

if st.button("Predict"):

    if news_text.strip() == "":
        st.warning("Please enter news text.")
    else:
        manual_testing(news_text)
