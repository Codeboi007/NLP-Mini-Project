import re
from typing import Dict, List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def split_into_passages(text: str) -> List[str]:
    raw_parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    passages = [part.strip() for part in raw_parts if part and part.strip()]
    return passages


def retrieve_relevant_passages(query: str, context: str, top_k: int = 3) -> List[Dict]:
    passages = split_into_passages(context)
    if not passages:
        return []

    documents = passages + [query]
    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform(documents)

    query_vector = tfidf[-1]
    passage_vectors = tfidf[:-1]
    similarity_scores = cosine_similarity(query_vector, passage_vectors).flatten()

    ranked_indices = similarity_scores.argsort()[::-1][: max(1, top_k)]
    results: List[Dict] = []
    for idx in ranked_indices:
        results.append(
            {
                "passage": passages[int(idx)],
                "score": float(similarity_scores[int(idx)]),
                "index": int(idx),
            }
        )

    return results
