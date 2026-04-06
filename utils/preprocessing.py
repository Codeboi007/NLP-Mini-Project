import re


def clean_text(text, aggressive=False, lower=True):
    text = str(text)
    text = re.sub(r"<.*?>", " ", text)  # remove HTML tags
    if lower:
        text = text.lower()

    if aggressive:
        # For English-heavy tasks like sentiment where punctuation/symbols are often noise.
        text = re.sub(r"[^a-zA-Z\s]", " ", text)
    else:
        # Keep multilingual characters (Hindi/Kannada, etc.) for MT and related tasks.
        text = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_valid_text(text, min_length=3):
    return bool(text) and len(str(text).strip()) >= min_length
