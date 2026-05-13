import re
from typing import Dict

from modules.information_retrieval import retrieve_relevant_passages

GENERIC_WHO_ANSWERS = {
    "this",
    "that",
    "these",
    "those",
    "the",
    "a",
    "an",
    "it",
    "they",
    "we",
    "you",
    "i",
    "article",
    "page",
    "news",
    "report",
    "story",
}


def _normalized_token(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


def _is_generic_who_answer(answer: str) -> bool:
    token = _normalized_token(answer)
    return not token or token in GENERIC_WHO_ANSWERS


def _extract_short_answer(question: str, evidence: str) -> str:
    q = question.strip().lower()

    if q.startswith("when"):
        date_match = re.search(
            r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
            r"\d{4}|"
            r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}(,\s*\d{4})?)\b",
            evidence,
            flags=re.IGNORECASE,
        )
        if date_match:
            return date_match.group(0)
        return "Not found"

    if q.startswith("how many") or q.startswith("how much"):
        number_match = re.search(r"\b\d+(?:\.\d+)?\b", evidence)
        if number_match:
            return number_match.group(0)
        return "Not found"

    if q.startswith("who"):
        name_matches = re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\b", evidence)
        for candidate in name_matches:
            if not _is_generic_who_answer(candidate):
                return candidate
        return "Not found"

    return evidence


def _is_acceptable_answer(question: str, answer: str, evidence: str) -> bool:
    if not answer or answer.strip() == "":
        return False
    if answer == "Not found":
        return False
    if question.strip().lower().startswith("who") and _is_generic_who_answer(answer):
        return False
    if answer.strip().lower() == evidence.strip().lower() and question.strip().lower().startswith("who"):
        return False
    return True


def answer_question(question: str, context: str, top_k: int = 3) -> Dict:
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    if not context or not context.strip():
        raise ValueError("Context cannot be empty.")

    ranked_passages = retrieve_relevant_passages(question, context, top_k=top_k)
    if not ranked_passages:
        raise ValueError("Could not find relevant content in the provided context.")

    selected_match = ranked_passages[0]
    answer_text = "Not found"
    for candidate_match in ranked_passages:
        candidate_evidence = candidate_match["passage"]
        candidate_answer = _extract_short_answer(question, candidate_evidence)
        if _is_acceptable_answer(question, candidate_answer, candidate_evidence):
            selected_match = candidate_match
            answer_text = candidate_answer
            break

    if answer_text == "Not found":
        if question.strip().lower().startswith("what"):
            answer_text = selected_match["passage"]
        else:
            answer_text = "Not found"
    evidence = selected_match["passage"]

    return {
        "answer": answer_text,
        "evidence": evidence,
        "confidence": round(selected_match["score"], 4),
        "top_matches": ranked_passages,
    }
