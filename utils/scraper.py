import re

import requests
from bs4 import BeautifulSoup


def extract_paragraph_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    # Remove noisy non-content blocks before paragraph extraction.
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
        tag.decompose()

    paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    joined_text = " ".join(part for part in paragraphs if part)
    return re.sub(r"\s+", " ", joined_text).strip()


def scrape_text_from_url(url: str, timeout: int = 12) -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        )
    }
    response = requests.get(url, timeout=timeout, headers=headers)
    response.raise_for_status()

    extracted_text = extract_paragraph_text(response.text)
    if not extracted_text:
        raise ValueError("No paragraph text was extracted from this URL.")
    return extracted_text
