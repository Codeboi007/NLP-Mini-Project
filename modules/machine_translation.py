from typing import Dict, List, Tuple


MODEL_NAME = "facebook/nllb-200-distilled-600M"
LANGUAGE_CODES: Dict[str, str] = {
    "English": "eng_Latn",
    "Hindi": "hin_Deva",
    "Kannada": "kan_Knda",
}

_MODEL_CACHE: Dict[str, Tuple[object, object]] = {}


def get_supported_languages() -> List[str]:
    return list(LANGUAGE_CODES.keys())


def _load_translation_components(model_name: str = MODEL_NAME) -> Tuple[object, object]:
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "Machine translation requires 'transformers', 'torch', and 'sentencepiece'."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    _MODEL_CACHE[model_name] = (tokenizer, model)
    return tokenizer, model


def translate_text(
    text: str,
    source_language: str,
    target_language: str,
    max_length: int = 256,
    model_name: str = MODEL_NAME,
) -> str:
    if source_language not in LANGUAGE_CODES:
        raise ValueError(f"Unsupported source language: {source_language}")
    if target_language not in LANGUAGE_CODES:
        raise ValueError(f"Unsupported target language: {target_language}")
    if source_language == target_language:
        raise ValueError("Source and target languages must be different.")

    tokenizer, model = _load_translation_components(model_name=model_name)
    tokenizer.src_lang = LANGUAGE_CODES[source_language]

    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    target_token_id = tokenizer.convert_tokens_to_ids(LANGUAGE_CODES[target_language])
    generated_tokens = model.generate(
        **encoded,
        forced_bos_token_id=target_token_id,
        max_length=max_length,
    )

    translated = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
    return translated.strip()
