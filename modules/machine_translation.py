import os
from typing import Dict, List, Tuple

import requests

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


MODEL_NAME = "facebook/nllb-200-distilled-600M"
NLLB_LANGUAGE_CODES: Dict[str, str] = {
    "English": "eng_Latn",
    "Hindi": "hin_Deva",
    "Kannada": "kan_Knda",
}
GOOGLE_LANGUAGE_CODES: Dict[str, str] = {
    "English": "en",
    "Hindi": "hi",
    "Kannada": "kn",
}
GOOGLE_TRANSLATE_ENDPOINT = "https://translate.googleapis.com/translate_a/single"

_MODEL_CACHE: Dict[str, Tuple[object, object]] = {}


def get_supported_languages() -> List[str]:
    return list(NLLB_LANGUAGE_CODES.keys())


def _translate_with_google(text: str, source_language: str, target_language: str) -> str:
    params = {
        "client": "gtx",
        "sl": GOOGLE_LANGUAGE_CODES[source_language],
        "tl": GOOGLE_LANGUAGE_CODES[target_language],
        "dt": "t",
        "q": text,
    }
    response = requests.get(GOOGLE_TRANSLATE_ENDPOINT, params=params, timeout=20)
    response.raise_for_status()

    payload = response.json()
    translated_chunks = [item[0] for item in payload[0] if item and item[0]]
    translated_text = "".join(translated_chunks).strip()
    if not translated_text:
        raise ValueError("Google translation returned an empty response.")
    return translated_text


def _load_translation_components(
    model_name: str = MODEL_NAME, local_files_only: bool = False
) -> Tuple[object, object]:
    cache_key = f"{model_name}|local_only={local_files_only}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]
    if model_name in _MODEL_CACHE and not local_files_only:
        return _MODEL_CACHE[model_name]

    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "Machine translation requires 'transformers', 'torch', and 'sentencepiece'."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, local_files_only=local_files_only)
    _MODEL_CACHE[cache_key] = (tokenizer, model)
    if not local_files_only:
        _MODEL_CACHE[model_name] = (tokenizer, model)
    return tokenizer, model


def translate_text(
    text: str,
    source_language: str,
    target_language: str,
    max_length: int = 256,
    model_name: str = MODEL_NAME,
    backend: str = "auto",
) -> str:
    if source_language not in NLLB_LANGUAGE_CODES:
        raise ValueError(f"Unsupported source language: {source_language}")
    if target_language not in NLLB_LANGUAGE_CODES:
        raise ValueError(f"Unsupported target language: {target_language}")
    if source_language == target_language:
        raise ValueError("Source and target languages must be different.")

    if backend not in {"auto", "google", "nllb"}:
        raise ValueError("backend must be one of: auto, google, nllb")

    if backend in {"auto", "google"}:
        try:
            return _translate_with_google(text, source_language, target_language)
        except Exception:
            if backend == "google":
                raise

    local_files_only = backend == "auto"
    try:
        tokenizer, model = _load_translation_components(
            model_name=model_name,
            local_files_only=local_files_only,
        )
    except Exception as exc:
        if backend == "auto":
            raise RuntimeError(
                "Online translator is unavailable and local MT model is not cached yet. "
                "Use network access for online translation or run once with backend='nllb' "
                "to download the local model."
            ) from exc
        raise

    tokenizer.src_lang = NLLB_LANGUAGE_CODES[source_language]

    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    target_token_id = tokenizer.convert_tokens_to_ids(NLLB_LANGUAGE_CODES[target_language])
    generated_tokens = model.generate(
        **encoded,
        forced_bos_token_id=target_token_id,
        max_length=max_length,
    )

    translated = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
    return translated.strip()
