import streamlit as st
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import string
import os
import pandas as pd

# ---------- CONFIG ----------
st.set_page_config(page_title="Spam Classifier", page_icon="📩", layout="centered")

# ---------- NLTK SETUP ----------
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# ---------- NLP ----------
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)
    text = [i for i in text if i.isalnum()]
    text = [i for i in text if i not in stop_words and i not in string.punctuation]
    text = [ps.stem(i) for i in text]
    return " ".join(text)

# ---------- LOAD MODEL ----------
base_dir = os.path.dirname(__file__)
tfidf = pickle.load(open(os.path.join(base_dir, 'vectorizer.pkl'), 'rb'))
model = pickle.load(open(os.path.join(base_dir, 'model.pkl'), 'rb'))

feature_names = tfidf.get_feature_names_out()

# ---------- SESSION ----------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------- UI ----------
st.title("📩 Email/SMS Spam Classifier")
st.markdown("### Detect whether a message is Spam or Not Spam")

# ---------- INPUT ----------
message = st.text_area("✉️ Enter your message", height=120)

col1, col2 = st.columns(2)

# ---------- FUNCTIONS ----------
def get_top_words(vector):
    sorted_items = vector.toarray()[0].argsort()[::-1][:10]
    return [feature_names[i] for i in sorted_items]

# ---------- PREDICT ----------
with col1:
    if st.button("🚀 Predict"):
        if message.strip() == "":
            st.warning("Please enter a message")
        else:
            transform_sms = transform_text(message)
            vector_input = tfidf.transform([transform_sms])

            result = model.predict(vector_input)[0]
            prob = model.predict_proba(vector_input)[0]

            confidence = max(prob) * 100
            label = "Spam 🚨" if result == 1 else "Not Spam ✅"

            # Save history
            st.session_state.history.append({
                "message": message,
                "result": label,
                "confidence": f"{confidence:.2f}%"
            })

            # Display result
            st.subheader("Result:")
            if result == 1:
                st.error(label)
            else:
                st.success(label)

            st.info(f"Confidence: {confidence:.2f}%")

            # Word importance
            top_words = get_top_words(vector_input)
            st.markdown("### 🔍 Important Words")
            st.write(", ".join(top_words))

# ---------- CLEAR HISTORY ----------
with col2:
    if st.button("🗑️ Clear History"):
        st.session_state.history = []

# ---------- HISTORY ----------
st.markdown("---")
st.subheader("📜 Prediction History")

if len(st.session_state.history) == 0:
    st.write("No predictions yet.")
else:
    for item in reversed(st.session_state.history):
        st.markdown(f"""
        **Message:** {item['message']}  
        **Result:** {item['result']}  
        **Confidence:** {item['confidence']}
        ---
        """)

# ---------- CSV UPLOAD ----------
st.markdown("## 📂 Bulk Prediction via CSV")

uploaded_file = st.file_uploader("Upload CSV (must have 'message' column)", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    if "message" not in df.columns:
        st.error("CSV must contain a 'message' column")
    else:
        predictions = []
        confidence_scores = []

        for msg in df["message"]:
            processed = transform_text(str(msg))
            vector = tfidf.transform([processed])

            pred = model.predict(vector)[0]
            prob = model.predict_proba(vector)[0]

            predictions.append("Spam" if pred == 1 else "Not Spam")
            confidence_scores.append(f"{max(prob)*100:.2f}%")

        df["Prediction"] = predictions
        df["Confidence"] = confidence_scores

        st.dataframe(df)

        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download Results", csv, "predictions.csv", "text/csv")