from typing import Dict, List

from modules.information_retrieval import retrieve_relevant_passages
from modules.machine_translation import translate_text
from modules.question_answering import answer_question
from modules.sentiment import analyze_sentiment
from utils.preprocessing import clean_text, is_valid_text


AUTOMATION_QUESTIONS: List[str] = [
    "What is the main topic of this page?",
    "Who is mentioned on this page?",
    "When did this event happen?",
]


def run_website_automation(
    raw_text: str,
    translation_source_language: str = "English",
    include_translation: bool = False,
) -> Dict:
    general_text = clean_text(raw_text, aggressive=False, lower=False)
    if not is_valid_text(general_text, min_length=20):
        raise ValueError("Not enough clean text extracted from the page for automation.")

    sentiment_text = clean_text(raw_text, aggressive=True, lower=True)
    sentiment_label, sentiment_scores = analyze_sentiment(sentiment_text)

    key_passages = retrieve_relevant_passages(
        query="main topic important details",
        context=general_text,
        top_k=3,
    )

    qa_results: List[Dict] = []
    for question in AUTOMATION_QUESTIONS:
        try:
            qa_output = answer_question(question, general_text, top_k=3)
            qa_results.append(
                {
                    "question": question,
                    "answer": qa_output["answer"],
                    "confidence": qa_output["confidence"],
                    "evidence": qa_output["evidence"],
                }
            )
        except Exception as exc:
            qa_results.append(
                {
                    "question": question,
                    "answer": "Not found",
                    "confidence": 0.0,
                    "evidence": str(exc),
                }
            )

    translations: Dict[str, str] = {}
    if include_translation:
        translation_preview = general_text[:500]
        for target_language in ["Hindi", "Kannada"]:
            if translation_source_language == target_language:
                translations[target_language] = translation_preview
                continue

            try:
                translations[target_language] = translate_text(
                    translation_preview,
                    source_language=translation_source_language,
                    target_language=target_language,
                    backend="auto",
                )
            except Exception as exc:
                translations[target_language] = f"Unavailable: {exc}"

    return {
        "text_length": len(general_text),
        "sentiment": {"label": sentiment_label, "scores": sentiment_scores},
        "key_passages": key_passages,
        "qa_results": qa_results,
        "translations": translations,
    }
