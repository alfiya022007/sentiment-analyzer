# analysis.py

import pandas as pd
import numpy as np
import re
import joblib
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import io
import base64
import seaborn as sns

# --- 1. MOCK DATASET for Training/Demo ---
# In a real project, you would load a large, labeled dataset.
data = {
    'review': [
        "The product is absolutely amazing and perfect.",
        "I hate this item, it broke on the first day.",
        "It's okay, nothing special, very neutral experience.",
        "Fast shipping and great value, I'm joyful!",
        "This caused me so much anger and frustration.",
        "I was deeply saddened by the poor quality control.",
        "Neutral feeling, just an average purchase.",
        "Excellent build quality and thoughtful design.",
        "The worst customer service I have ever dealt with.",
        "A truly satisfactory and wonderful experience."
    ],
    'sentiment': ['Positive', 'Negative', 'Neutral', 'Positive', 'Negative', 'Negative', 'Neutral', 'Positive', 'Negative', 'Positive'],
    # Mock emotion for demo/dashboard
    'emotion': ['joy', 'anger', 'neutral', 'joy', 'anger', 'sadness', 'neutral', 'joy', 'anger', 'joy'] 
}
df = pd.DataFrame(data)

# --- 2. PREPROCESSING ---
STOPWORDS = set(stopwords.words('english'))

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text) # Remove punctuation/numbers
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in STOPWORDS and len(word) > 1]
    return " ".join(tokens)

df['processed_review'] = df['review'].apply(preprocess_text)

# --- 3. MODEL TRAINING (Sentiment Classification - Multinomial Naive Bayes) ---
X = df['processed_review']
y = df['sentiment']

# Vectorization (TF-IDF)
vectorizer = TfidfVectorizer(ngram_range=(1, 2))
X_vectorized = vectorizer.fit_transform(X)

# Train the model (Naive Bayes is a simple, effective starting point)
# In a real scenario, you'd use train_test_split first. Here we train on all for demo.
model = MultinomialNB()
model.fit(X_vectorized, y)

# Save the model and vectorizer
joblib.dump(model, 'sentiment_model.pkl')
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')

# --- 4. DATA LOADING & ANALYSIS FUNCTION for Flask ---

# Load saved components
LOADED_MODEL = joblib.load('sentiment_model.pkl')
LOADED_VECTORIZER = joblib.load('tfidf_vectorizer.pkl')

def get_sentiment(text):
    """Predicts sentiment for new text."""
    processed_text = preprocess_text(text)
    vectorized_text = LOADED_VECTORIZER.transform([processed_text])
    return LOADED_MODEL.predict(vectorized_text)[0]

def generate_word_cloud(texts, sentiment_filter=None):
    """Generates a word cloud image from a list of texts."""
    if sentiment_filter:
        filtered_texts = df[df['sentiment'] == sentiment_filter]['processed_review'].tolist()
    else:
        filtered_texts = df['processed_review'].tolist()

    if not filtered_texts:
        return None

    full_text = " ".join(filtered_texts)
    
    # Create and generate a word cloud image
    wordcloud = WordCloud(
        width=800, 
        height=400, 
        background_color='white', 
        stopwords=STOPWORDS,
        collocations=False
    ).generate(full_text)
    
    # Convert image to base64 string for Flask template
    img = io.BytesIO()
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(img, format='png')
    plt.close()
    img.seek(0)
    return base64.b64encode(img.getvalue()).decode()

def generate_emotion_chart():
    """Generates a bar chart for emotion distribution."""
    plt.figure(figsize=(7, 5))
    # Use seaborn for a professional look
    sns.countplot(x='emotion', data=df, order=df['emotion'].value_counts().index, palette='viridis')
    plt.title('Emotion Distribution')
    plt.xlabel('Emotion')
    plt.ylabel('Count')
    plt.tight_layout()
    
    # Convert chart to base64 string
    img = io.BytesIO()
    plt.savefig(img, format='png')
    plt.close()
    img.seek(0)
    return base64.b64encode(img.getvalue()).decode()

def get_sentiment_summary():
    """Calculates and returns sentiment summary statistics."""
    summary = df['sentiment'].value_counts(normalize=True).mul(100).round(1).to_dict()
    # Ensure all three classes are present for consistent display
    for s in ['Positive', 'Negative', 'Neutral']:
        if s not in summary:
            summary[s] = 0.0
    return summary