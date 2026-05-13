# Text Helper - NLP Mini Project

A Streamlit-based web application for Natural Language Processing tasks. Analyze sentiment, translate text, answer questions, and generate automated reports from websites.

## Features

- **Tone Check**: Analyze sentiment of text using VADER (Valence Aware Dictionary and sEntiment Reasoner)
- **Language Converter**: Translate text between English, Hindi, and Kannada using both local models and Google Translate API
- **Ask from Text**: Extract answers to questions from provided text using information retrieval and question answering models
- **Website Quick Report**: Automatically generate comprehensive reports from website content, including sentiment analysis, key passages, and auto-generated Q&A with optional translation

## Installation

### Prerequisites
- Python 3.8 or higher
- pip or conda

### Setup

1. Clone or navigate to the project directory:
```bash
cd "NLP Mini Project"
```

2. Install dependencies:
```bash
pip install streamlit nltk transformers requests beautifulsoup4
```

Or using conda:
```bash
conda install -c conda-forge streamlit nltk transformers requests beautifulsoup4
```

## Usage

Run the application:
```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`.

### Application Modes

**Text Source:**
- **Paste Text**: Directly enter or paste text content
- **URL**: Provide a website URL for automatic text extraction

**Applications:**

1. **Tone Check**
   - Analyze the sentiment of your text
   - Returns: Positive, Negative, or Neutral with detailed scores

2. **Language Converter**
   - Translate text between supported languages
   - Supports: English, Hindi, Kannada
   - Uses fast online translation with local model caching

3. **Ask from Text**
   - Ask questions about the provided text
   - System retrieves relevant passages and generates answers

4. **Website Quick Report**
   - Scrapes text from a website URL
   - Generates automatic report with:
     - Tone/sentiment analysis
     - Key passages extraction
     - Auto-generated Q&A (Who, When, What)
     - Optional translation preview

## Project Structure

```
.
├── app.py                          # Main Streamlit application
├── modules/
│   ├── sentiment.py               # Sentiment analysis using VADER
│   ├── machine_translation.py     # Text translation module
│   ├── question_answering.py      # Q&A extraction module
│   ├── information_retrieval.py   # Key passage retrieval
│   ├── classification.py          # Text classification utilities
│   └── web_automation.py          # Automated website analysis
├── utils/
│   ├── preprocessing.py           # Text cleaning and validation
│   ├── scraper.py                 # Website text extraction
│   └── __pycache__/
└── readme.md                       # This file
```

## Technologies Used

- **Streamlit**: Web UI framework
- **NLTK**: Sentiment analysis (VADER)
- **Transformers**: NLP models (question answering, information retrieval)
- **BeautifulSoup**: Web scraping
- **Google Translate API**: Online translation service

## Supported Languages

- English
- Hindi
- Kannada

## Notes

- The application automatically downloads required NLTK data on first run
- Website scraping depends on page structure and may require adjustments for different sites
- Translation uses Google Translate API for speed, with local model caching as fallback
- Sentiment analysis works best with English text

## Future Enhancements

- Support for additional languages
- Multi-page document handling
- Improved web scraping for complex layouts
- Custom model fine-tuning
- Export reports to PDF/Word

## License

This project is provided as-is for educational purposes.
