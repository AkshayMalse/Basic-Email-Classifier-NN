import streamlit as st
import joblib
import torch
import numpy as np
import re
import json
from torch import nn

class SpamClassifier(nn.Module):
    def __init__(self, input_size):
        super(SpamClassifier, self).__init__()
        self.fc1 = nn.Linear(input_size, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 2)
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.relu(self.fc3(x))
        x = self.dropout(x)
        x = self.fc4(x)
        return x

@st.cache_resource
def load_resources():
    nb_model = joblib.load('nbmodel.pkl')
    scaler = joblib.load('feature.pkl')
    input_size = 3000
    nn_model = SpamClassifier(input_size)
    nn_model.load_state_dict(torch.load('nn.pth', map_location=torch.device('cpu')))
    nn_model.eval()
    with open('word_features.json', 'r') as f:
        word_features = json.load(f)
    
    return nb_model, scaler, nn_model, word_features
nb_model, scaler, nn_model, word_features = load_resources()
def preprocess_email(email_text, word_list):
    clean_text = re.sub(r'[^a-zA-Z\s]', '', email_text).lower()
    words = clean_text.split()
    features = np.zeros(len(word_list))
    word_counts = {}
    for word in words:
        word_counts[word] = word_counts.get(word, 0) + 1
    for i, word in enumerate(word_list):
        if word in word_counts:
            features[i] = word_counts[word]
    return features

st.set_page_config(page_title="Email Spam Classifier", layout="wide")
st.title("Smart Email Classifier")
st.subheader("Detect spam emails with NN")

email_text = st.text_area("Paste email content:", height=250,placeholder="Enter email text here")

if st.button("Analyze Email", type="primary"):
    if email_text.strip():
        with st.spinner("Processing"):
            features = preprocess_email(email_text, word_features)
            nb_pred = nb_model.predict([features])[0]
            nb_proba = nb_model.predict_proba([features])[0]
            features_scaled = scaler.transform([features.astype(np.float32)])
            features_tensor = torch.tensor(features_scaled, dtype=torch.float32)
            with torch.no_grad():
                nn_output = nn_model(features_tensor)
                nn_proba = torch.softmax(nn_output, dim=1).numpy()[0]
                nn_pred = np.argmax(nn_proba)
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Naive Bayes Model")
            st.metric("Prediction", "SPAM" if nb_pred == 1 else "NOT SPAM")
            nb_confidence = float(max(nb_proba))
            st.write("Confidence: " + str(round(nb_confidence*100, 1)) + "%")
            st.progress(nb_confidence)
            
        with col2:
            st.subheader("Neural Network Model")
            st.metric("Prediction", "SPAM" if nn_pred == 1 else "NOT SPAM")
            nn_confidence = float(max(nn_proba))
            st.write("Confidence: " + str(round(nn_confidence*100, 1)) + "%")
            st.progress(nn_confidence)

        if nn_pred == 1:
            st.error("This email is likely SPAM!")
        else:
            st.success("This email appears to be legitimate")
        st.subheader("Top Words in Email")
        word_counts = {}
        clean_text = re.sub(r'[^a-zA-Z\s]', '', email_text).lower()
        for word in clean_text.split():
            if word in word_features:
                word_counts[word] = word_counts.get(word, 0) + 1
                
        if word_counts:
            top_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            st.write("Most frequent words in your email:")
            for word, count in top_words:
                st.write("- " + word + " (appeared " + str(count) + " times)")
        else:
            st.info("No significant words detected in email")
    else:
        st.warning("Please enter email text")
st.markdown("---")
st.markdown("""
### About This Classifier
- **Dataset**: 5000 emails with 3,000 word features
- **Models**:
  - Naive Bayes: Traditional probabilistic model
  - Neural Network: Deep learning model with 4 layers
- **Accuracy**:
  - Naive Bayes: Approximately 95%
  - Neural Network: Approximately 97%
""")