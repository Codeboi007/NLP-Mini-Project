import streamlit as st

from modules.machine_translation import get_supported_languages, translate_text
from modules.question_answering import answer_question
from modules.sentiment import analyze_sentiment
from modules.web_automation import run_website_automation
from utils.preprocessing import clean_text, is_valid_text
from utils.scraper import scrape_text_from_url

st.set_page_config(page_title="Text Helper", layout="wide")

APP_TONE_CHECK = "Tone Check"
APP_LANGUAGE_CONVERTER = "Language Converter"
APP_ASK_FROM_TEXT = "Ask from Text"
APP_WEBSITE_REPORT = "Website Quick Report"

st.title("Text Helper")
st.caption("Use plain text or a website URL to quickly get useful insights.")

with st.expander("URL Ideas"):
    st.write("1. Pull text from a news/blog page URL.")
    st.write("2. Run a quick report with tone, key points, and auto Q&A.")
    st.write("3. Add translation preview for local-language sharing.")

with st.sidebar:
    st.header("Controls")
    input_source = st.radio("Text source", ["Paste Text", "URL"])
    application = st.selectbox(
        "Choose app",
        [
            APP_TONE_CHECK,
            APP_LANGUAGE_CONVERTER,
            APP_ASK_FROM_TEXT,
            APP_WEBSITE_REPORT,
        ],
    )

user_input = ""
url_input = ""
if input_source == "Paste Text":
    user_input = st.text_area("Text / Context", height=220)
else:
    url_input = st.text_input("Website URL")

source_language = "English"
target_language = "Hindi"
question_input = ""
automation_source_language = "English"
automation_include_translation = False
if application == APP_LANGUAGE_CONVERTER:
    supported_languages = get_supported_languages()
    source_language = st.selectbox("From language", supported_languages, index=0)
    target_choices = [lang for lang in supported_languages if lang != source_language]
    target_language = st.selectbox("To language", target_choices, index=0)
    st.caption("Uses fast online translation first, then local cache if available.")
elif application == APP_ASK_FROM_TEXT:
    question_input = st.text_input("Your question")
elif application == APP_WEBSITE_REPORT:
    supported_languages = get_supported_languages()
    automation_source_language = st.selectbox(
        "Translation preview source language",
        supported_languages,
        index=0,
    )
    automation_include_translation = st.checkbox(
        "Include translation preview",
        value=False,
    )
    st.caption("Best with URL source for full auto-report.")

if st.button("Run"):
    if application == APP_WEBSITE_REPORT and input_source != "URL":
        st.warning("Website Quick Report works best with URL source. Switch to URL.")
        st.stop()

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

    if application == APP_TONE_CHECK:
        text = clean_text(raw_text, aggressive=True, lower=True)
    elif application in {APP_LANGUAGE_CONVERTER, APP_ASK_FROM_TEXT}:
        text = clean_text(raw_text, aggressive=False, lower=False)
    else:
        text = raw_text

    if application != APP_WEBSITE_REPORT and not is_valid_text(text):
        st.warning("Text is empty or too short after cleaning.")
    else:
        if application == APP_TONE_CHECK:
            label, score = analyze_sentiment(text)

            st.subheader("Result:")
            st.write("Tone:", label)
            st.write("Scores:", score)
        elif application == APP_LANGUAGE_CONVERTER:
            if len(text) > 1200:
                st.info("Input is long. Translating first 1200 characters for faster response.")
            text_for_translation = text[:1200]

            try:
                with st.spinner("Translating..."):
                    translated_text = translate_text(
                        text_for_translation,
                        source_language=source_language,
                        target_language=target_language,
                        backend="auto",
                    )
            except Exception as exc:
                st.error(f"Translation failed: {exc}")
                st.stop()

            st.subheader("Translation")
            st.write(f"{source_language} -> {target_language}")
            st.write(translated_text)
        elif application == APP_ASK_FROM_TEXT:
            if not question_input.strip():
                st.warning("Please enter a question.")
                st.stop()

            try:
                with st.spinner("Finding answer..."):
                    qa_result = answer_question(
                        question=question_input.strip(),
                        context=text,
                        top_k=3,
                    )
            except Exception as exc:
                st.error(f"Question answering failed: {exc}")
                st.stop()

            st.subheader("Answer")
            st.write(qa_result["answer"])
            st.caption(f"Confidence score: {qa_result['confidence']}")

            st.subheader("Evidence")
            st.write(qa_result["evidence"])

            st.subheader("Top Relevant Passages")
            for match in qa_result["top_matches"]:
                st.write(f"- score={round(match['score'], 4)} | {match['passage']}")
        elif application == APP_WEBSITE_REPORT:
            try:
                with st.spinner("Running website automation pipeline..."):
                    automation_result = run_website_automation(
                        raw_text=raw_text,
                        translation_source_language=automation_source_language,
                        include_translation=automation_include_translation,
                    )
            except Exception as exc:
                st.error(f"Website automation failed: {exc}")
                st.stop()

            st.subheader("Automation Summary")
            st.write(f"Processed text length: {automation_result['text_length']} characters")

            st.markdown("**Sentiment**")
            st.write("Label:", automation_result["sentiment"]["label"])
            st.write("Scores:", automation_result["sentiment"]["scores"])

            st.markdown("**Key Passages**")
            for item in automation_result["key_passages"]:
                st.write(f"- score={round(item['score'], 4)} | {item['passage']}")

            st.markdown("**Auto Q&A**")
            for qa_item in automation_result["qa_results"]:
                st.write(f"Q: {qa_item['question']}")
                st.write(f"A: {qa_item['answer']}")
                st.caption(f"confidence={qa_item['confidence']}")
                st.caption(f"evidence: {qa_item['evidence']}")

            st.markdown("**Translation Preview**")
            if not automation_result["translations"]:
                st.write("Skipped (enable 'Include translation preview' to run this step).")
            else:
                for lang, translated in automation_result["translations"].items():
                    st.write(f"{lang}:")
                    st.write(translated)
