import streamlit as st

from modules.machine_translation import get_supported_languages, translate_text
from modules.sentiment import analyze_sentiment
from utils.preprocessing import clean_text, is_valid_text
from utils.scraper import scrape_text_from_url

st.title("Unified NLP System")

# Source selection
input_source = st.radio("Choose input source", ["Paste Text", "URL"])

user_input = ""
url_input = ""
if input_source == "Paste Text":
    user_input = st.text_area("Enter text:")
else:
    url_input = st.text_input("Enter URL to scrape:")

# Task selection
task = st.selectbox("Select Task", ["Sentiment Analysis", "Machine Translation"])

source_language = "English"
target_language = "Hindi"
if task == "Machine Translation":
    supported_languages = get_supported_languages()
    source_language = st.selectbox("Source language", supported_languages, index=0)
    target_choices = [lang for lang in supported_languages if lang != source_language]
    target_language = st.selectbox("Target language", target_choices, index=0)

if st.button("Run"):
    if input_source == "Paste Text":
        raw_text = user_input
    else:
        if url_input.strip() == "":
            st.warning("Please enter a URL")
            st.stop()
        try:
            raw_text = scrape_text_from_url(url_input.strip())
            st.caption(f"Scraped text length: {len(raw_text)} characters")
        except Exception as exc:
            st.error(f"Scraping failed: {exc}")
            st.stop()

    if task == "Sentiment Analysis":
        text = clean_text(raw_text, aggressive=True, lower=True)
    else:
        text = clean_text(raw_text, aggressive=False, lower=False)

    if not is_valid_text(text):
        st.warning("Text is empty or too short after cleaning.")
    else:
        if task == "Sentiment Analysis":
            label, score = analyze_sentiment(text)

            st.subheader("Result:")
            st.write("Sentiment:", label)
            st.write("Scores:", score)
        elif task == "Machine Translation":
            if len(text) > 1200:
                st.info("Input is long. Translating first 1200 characters for faster response.")
            text_for_translation = text[:1200]

            try:
                translated_text = translate_text(
                    text_for_translation,
                    source_language=source_language,
                    target_language=target_language,
                )
            except Exception as exc:
                st.error(f"Translation failed: {exc}")
                st.stop()

            st.subheader("Translation")
            st.write(f"{source_language} -> {target_language}")
            st.write(translated_text)
