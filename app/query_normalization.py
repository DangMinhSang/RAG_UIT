"""Normalize UIT queries and tokenize documents for lexical retrieval."""

import json
from itertools import groupby
from pathlib import Path
from unicodedata import category, normalize


def _canonical_text(text: str) -> str:
    return normalize("NFC", normalize("NFC", text).lower())


def _is_word_char(char: str) -> bool:
    return char.isalnum() or char == "_" or category(char).startswith("M")


def tokenize(text: str) -> list[str]:
    """Return lowercase NFC word tokens without expanding acronyms."""
    return [
        "".join(chars)
        for is_word, chars in groupby(_canonical_text(text), _is_word_char)
        if is_word
    ]


class QueryNormalizer:
    def __init__(self, synonyms_path: Path | None = None) -> None:
        path = Path(__file__).with_name("uit_synonyms.json") if synonyms_path is None else synonyms_path
        mapping = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(mapping, dict) or not all(isinstance(value, str) for value in mapping.values()):
            raise ValueError("Synonyms must be a JSON object with string values")
        self._synonyms = {_canonical_text(key): _canonical_text(value) for key, value in mapping.items()}

    def normalize(self, query: str) -> str:
        """Expand whole acronym tokens while retaining query punctuation."""
        parts = []
        for is_word, chars in groupby(_canonical_text(query), _is_word_char):
            part = "".join(chars)
            parts.append(self._synonyms.get(part, part) if is_word else part)
        return normalize("NFC", " ".join("".join(parts).split()))
