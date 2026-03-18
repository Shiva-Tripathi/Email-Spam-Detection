import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import pickle
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Streamlit UI configuration must be the first command
st.set_page_config(page_title="Email Spam Detector", page_icon="✉️", layout="centered")

# Download NLTK data if not already downloaded
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

# Load the necessary files
@st.cache_resource
def load_resources():
    model = tf.keras.models.load_model('gru_model.keras')
    with open('tokenizer.pkl', 'rb') as f:
        tokenizer = pickle.load(f)
    with open('config.pkl', 'rb') as f:
        config = pickle.load(f)
    with open('label_mapping.pkl', 'rb') as f:
        label_mapping = pickle.load(f)
    return model, tokenizer, config, label_mapping

model, tokenizer, config, label_mapping = load_resources()

max_length = config['max_length']
stops = set(stopwords.words('english'))

# Preprocessing functions (must match training preprocessing)
def remove_special(text):
    return text.translate(str.maketrans('', '', string.punctuation))

def remove_stopwords(text_tokens):
    return [word for word in text_tokens if word not in stops]

def remove_hyperlink(text):
    return re.sub(r"http\S+", "", text)

def preprocess_text(text):
    text = text.lower() # Lowercase
    text = remove_special(text) # Remove special characters
    text = remove_hyperlink(text) # Remove hyperlinks
    tokens = word_tokenize(text) # Tokenize
    tokens = remove_stopwords(tokens) # Remove stopwords
    text = ' '.join(tokens) # Join tokens back to string
    return text

# Streamlit UI
st.title("✉️ Email Spam Detector")
st.markdown("### Unleashing the power of GRU to filter unwanted emails!")
st.write("Paste an email message into the text box below to instantly check if it's spam or a legitimate (ham) message.")

# Sidebar
st.sidebar.header("About This App")
st.sidebar.info(
    "This application uses a Gated Recurrent Unit (GRU) neural network model "
    "to classify emails as either 'Spam' or 'Ham'. The model was trained "
    "on a dataset of combined email messages, and the text data was preprocessed "
    "by lowercasing, removing special characters, hyperlinks, and stopwords. "
    "The GRU model achieved superior performance compared to Simple RNN and LSTM models." # Added specific model info
)
st.sidebar.markdown(
    "Developed by: Your Name/Organization (Optional)"
)

user_input = st.text_area("📬 Enter Email Message Here:", height=250)

if st.button("🔍 Predict if Spam or Ham"):
    if user_input:
        with st.spinner('Analyzing email...'):
            # Preprocess the input
            processed_input = preprocess_text(user_input)

            # Convert text to sequences
            sequence = tokenizer.texts_to_sequences([processed_input])

            # Pad sequences
            padded_sequence = pad_sequences(sequence, maxlen=max_length, padding='post')

            # Make prediction
            prediction = model.predict(padded_sequence, verbose=0) # Suppress prediction verbose output
            predicted_class_index = (prediction > 0.5).astype(int)[0][0]

            # Get label from mapping
            predicted_label = label_mapping.get(predicted_class_index, "Unknown")

            st.subheader("Result:")
            if predicted_label == "Spam":
                st.error(f"🚨 This email is likely: **{predicted_label}**")
                st.write(f"Confidence Score (Spam): **{prediction[0][0]:.2f}**")
                st.info("Exercise caution! This email might be malicious or unsolicited.")
            else:
                st.success(f"✅ This email is likely: **{predicted_label}**")
                st.write(f"Confidence Score (Ham): **{1 - prediction[0][0]:.2f}**")
                st.info("This email appears to be safe.")
    else:
        st.warning("⚠️ Please enter an email message to predict.")

st.markdown("---")
st.markdown("#### How it works:")
st.markdown(
    "1. **Text Preprocessing**: The input email is cleaned by converting it to lowercase, "
    "removing punctuation, hyperlinks, and common English stopwords.\n\n"
    "2. **Tokenization & Padding**: The cleaned text is converted into numerical sequences "
    "and padded to a fixed length, ready for the neural network.\n\n"
    "3. **GRU Prediction**: The GRU model analyzes the processed text and outputs a "
    "probability score, which determines if the email is spam or ham."
)