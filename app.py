import streamlit as st
import pickle
import nltk
nltk.download('punkt_tab')
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import string
import os

nltk.download('punkt')
nltk.download('stopwords')
nltk.download(...)

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    text = [i for i in text if i.isalnum()]
    text = [i for i in text if i not in stop_words and i not in string.punctuation]
    text = [ps.stem(i) for i in text]

    return " ".join(text)

base_dir = os.path.dirname(__file__)

tfidf = pickle.load(open(os.path.join(base_dir, 'vectorizer.pkl'), 'rb'))
model = pickle.load(open(os.path.join(base_dir, 'model.pkl'), 'rb'))

st.title("Email/SMS Spam Classifier")

message = st.text_input("Enter the message to classify")

if st.button("Predict"):
    if message.strip() == "":
        st.warning("Please enter a message")
    else:
        transform_sms = transform_text(message)
        vector_input = tfidf.transform([transform_sms])
        result = model.predict(vector_input)[0]

        if result == 1:
            st.header("Spam")
        else:
            st.header("Not Spam")