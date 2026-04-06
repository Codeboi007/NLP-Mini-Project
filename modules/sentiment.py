import nltk
nltk.download('vader_lexicon')

from nltk.sentiment import SentimentIntensityAnalyzer

sia = SentimentIntensityAnalyzer()

def analyze_sentiment(text):
    score = sia.polarity_scores(text)
    
    if score['compound'] >= 0.05:
        return "Positive", score
    elif score['compound'] <= -0.05:
        return "Negative", score
    else:
        return "Neutral", score