# app.py

# Import necessary functions, including 'request' for handling form data
from flask import Flask, render_template, request, url_for, redirect
from analysis import generate_word_cloud, generate_emotion_chart, get_sentiment_summary, get_sentiment, df
import os

# Set up the base directory and Flask app
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, 'templates'))

@app.route('/')
def index():
    # 1. Get Summary Data
    sentiment_summary = get_sentiment_summary()
    
    # 2. Generate Visualizations
    positive_wc_img = generate_word_cloud(df['review'].tolist(), sentiment_filter='Positive')
    negative_wc_img = generate_word_cloud(df['review'].tolist(), sentiment_filter='Negative')
    emotion_chart_img = generate_emotion_chart()

    # 3. Sample New Review Prediction (Demonstration)
    # NOTE: This section remains for the main dashboard view
    sample_review = "This feature is totally broken, I am so angry, but the packaging was great."
    sample_sentiment = get_sentiment(sample_review)
    
    return render_template('dashboard.html', 
                            summary=sentiment_summary,
                            positive_wc=positive_wc_img,
                            negative_wc=negative_wc_img,
                            emotion_chart=emotion_chart_img,
                            sample_review=sample_review,
                            sample_sentiment=sample_sentiment,
                            review_data=df.head(5).to_dict('records')
                          )

# ----------------------------------------------------------------------
# NEW ROUTE FOR LIVE USER PREDICTION
# ----------------------------------------------------------------------
@app.route('/predict', methods=['GET', 'POST'])
def predict():
    """Handles the form submission and displays the live sentiment prediction."""
    sentiment = None
    review_text = ""
    
    if request.method == 'POST':
        # Get the text the user typed from the form input named 'user_review'
        review_text = request.form.get('user_review', '')
        
        if review_text:
            # Get the sentiment prediction from the model
            sentiment = get_sentiment(review_text)
            
    # Render the prediction page, passing the text and result
    # We use GET method to initially load the page, and POST to submit the data
    return render_template('predict.html', 
                           review=review_text, 
                           sentiment=sentiment)

if __name__ == '__main__':
    app.run(debug=True)