from __future__ import annotations

import re
import unicodedata


def normalize_match_text(text: str) -> str:
    """Normalize text for filename/keyword matching (case, accents, punctuation).

    Args:
        text (str): The text to normalize.

    Returns:
        str: The normalized text.
    """
    decomposed = unicodedata.normalize("NFKD", text or "")
    ascii_text = decomposed.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", " ", ascii_text.lower()).strip()
