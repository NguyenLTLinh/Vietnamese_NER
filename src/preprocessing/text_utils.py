"""Shared Unicode normalization and tokenization helpers for Vietnamese NER."""

import re
import unicodedata


SPACES = str.maketrans({
    "\u00a0": " ",
    "\u202f": " ",
    "\u200b": "",
    "\ufeff": "",
})

# Keep dates (3/12, 12-13/12), decimals/thousands (186.000, 1,5), dotted
# abbreviations (TP.HCM, TS.BS, S.I.S), single-letter initials (H., Đ.),
# hyphenated abbreviations (PGS-TS-BS), slashed units (đồng/lượng), ellipses,
# and underscores, while separating surrounding punctuation cleanly.
TOKEN_RE = re.compile(
    r"(?:https?://[^\s,;:!?\"')]+|www\.[^\s,;:!?\"')]+)"
    r"|\.\.\.|…"
    r"|\d+[A-Za-z]?-\d+(?:\.\d+)+"
    r"|\d+(?:[.,:/-]\d+)+"
    r"|(?:[A-ZÀ-ỴĐa-zà-ỵđ0-9]+\.)+[A-ZÀ-ỴĐa-zà-ỵđ0-9]+"
    r"|(?<!\w)[A-ZÀ-ỴĐ]\.(?=\s|$|[A-ZÀ-ỴĐ,(])"
    r"|[A-ZÀ-ỴĐ]{2,}(?:-[A-ZÀ-ỴĐ]{2,})+"
    r"|[A-Za-zÀ-ỹĐđ]+/[A-Za-zÀ-ỹĐđ]+"
    r"|[\w]+"
    r"|[^\s\w]",
    re.UNICODE,
)


def normalize_nfc(text: str) -> str:
    """Normalize whitespace characters and convert Unicode text to NFC."""
    return unicodedata.normalize("NFC", text.translate(SPACES))


def normalize_line(text: str) -> str:
    """Normalize a single line to NFC with collapsed ASCII spaces/tabs."""
    return re.sub(r"[ \t]+", " ", normalize_nfc(text)).strip()


def tokenize_text(text: str) -> list[str]:
    """Tokenize NFC-normalized Vietnamese text consistently across the pipeline."""
    return TOKEN_RE.findall(normalize_nfc(text))
