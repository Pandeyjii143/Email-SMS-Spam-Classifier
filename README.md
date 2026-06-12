📧 Email Spam Classifier

Overview

The Email Spam Classifier is a Machine Learning project that classifies emails or messages as Spam or Not Spam (Ham). The model is trained on labeled text data and uses Natural Language Processing (NLP) techniques to preprocess text and make accurate predictions.

Features

- Detects spam and legitimate messages
- Text preprocessing using NLP techniques
- Machine Learning-based classification
- User-friendly interface
- Fast and accurate predictions

Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Streamlit 
- Pickle

Machine Learning Workflow

1. Data Collection
2. Data Cleaning
3. Text Preprocessing
   - Lowercasing
   - Tokenization
   - Stopword Removal
   - Stemming
4. Feature Extraction using TF-IDF Vectorization
5. Model Training
6. Model Evaluation
7. Prediction

Dataset

The project uses a spam email/message dataset containing labeled examples of spam and ham messages.

Installation

Clone the repository:

git clone https:https://github.com/Pandeyjii143/Email-SMS-Spam-Classifier/

Navigate to the project directory:

cd email-spam-classifier

Install dependencies:

pip install -r requirements.txt

Run the application:

streamlit run app.py

Usage

1. Enter an email or message in the text box.
2. Click the Predict button.
3. The model will classify the message as:
   - Spam
   - Not Spam (Ham)

Project Structure

email-spam-classifier/
│
├── app.py
├── model.pkl
├── vectorizer.pkl
├── requirements.txt
├── spam.csv
├── notebook.ipynb
└── README.md

Future Improvements

- Deep Learning-based spam detection
- Email attachment analysis
- Multi-language support
- Real-time email integration
- Enhanced model performance

Author

Ravikishan Pandey

B.Tech in Artificial Intelligence & Machine Learning

License

This project is open-source and available under the MIT License.
