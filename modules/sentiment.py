import nltk
from nltk.data import find

try:
    find("sentiment/vader_lexicon.zip")
except LookupError:
    nltk.download("vader_lexicon", quiet=True)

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
