"""Shared Unicode NFC normalization, tokenization, and BIO annotation table export.

Run:
    python src/preprocessing/tokenize_sentences.py
    python src/preprocessing/tokenize_sentences.py --annotation-output data/annotation/ner_annotation.csv
"""

import argparse
import csv
import json
import os
import re
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import List, Optional


ROOT = Path(__file__).resolve().parents[2]

SPACES = str.maketrans({
    "\u00a0": " ",
    "\u202f": " ",
    "\u200b": "",
    "\ufeff": "",
})

# Keep URLs, ellipses, dates/times/numbers (3/12, 12-13/12, 186.000, 1,5),
# dotted abbreviations (TP.HCM, TS.BS, S.I.S), single-letter initials (H., Đ.),
# hyphenated abbreviations (PGS-TS-BS), slashed units (đồng/lượng), and underscores
# while separating surrounding punctuation cleanly.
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


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def normalize_nfc(text: str) -> str:
    """Normalize whitespace characters and convert Unicode text to NFC."""
    return unicodedata.normalize("NFC", text.translate(SPACES))


def normalize_line(text: str) -> str:
    """Normalize a single line to NFC with collapsed ASCII spaces/tabs."""
    return re.sub(r"[ \t]+", " ", normalize_nfc(text)).strip()


def tokenize_text(text: str) -> List[str]:
    """Tokenize NFC-normalized Vietnamese text consistently across the pipeline."""
    return TOKEN_RE.findall(normalize_nfc(text))


def write_annotation_csv(rows, output_path: Path, allow_regenerate: bool = False) -> int:
    """Expand tokenized sentence rows into a 5-column BIO annotation table."""
    if output_path.is_file() and not allow_regenerate:
        with output_path.open(encoding="utf-8-sig", newline="") as handle:
            existing = list(csv.DictReader(handle))
        if any((r.get("label") or "").strip() for r in existing):
            raise FileExistsError(f"Refusing to overwrite labeled annotation file: {output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8-sig", newline="", dir=output_path.parent, delete=False
        ) as target:
            temp_path = Path(target.name)
            writer = csv.DictWriter(
                target, fieldnames=["document_id", "sentence_id", "token_id", "token", "label"]
            )
            writer.writeheader()
            for row in rows:
                for token_id, token in enumerate(row["tokens"], 1):
                    writer.writerow({
                        "document_id": row["document_id"],
                        "sentence_id": row["sentence_id"],
                        "token_id": token_id,
                        "token": token,
                        "label": "",
                    })
                    count += 1
        os.replace(temp_path, output_path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return count


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("--input", dest="input_option", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("data/processed/tokenized_sentences.csv"))
    parser.add_argument("--annotation-output", type=Path, default=None,
                        help="Optional path to also write a 5-column BIO annotation CSV.")
    parser.add_argument("--allow-regenerate", action="store_true",
                        help="Allow overwriting an annotation CSV that already contains labels.")
    args = parser.parse_args()

    input_path = resolve(args.input_option or args.input or Path("data/processed/segmented_documents.csv"))
    output_path = resolve(args.output)
    if not input_path.is_file():
        parser.error(f"Cannot find segmented CSV: {input_path}")

    with input_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not {"document_id", "sentence_id", "sentence"}.issubset(reader.fieldnames):
            raise ValueError("Segmented CSV must contain document_id, sentence_id, and sentence.")
        raw_rows = list(reader)

    tokenized_rows = []
    for row in raw_rows:
        tokens = tokenize_text(row["sentence"])
        tokenized_rows.append({
            "document_id": row["document_id"],
            "sentence_id": row["sentence_id"],
            "tokens": tokens,
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8-sig", newline="", dir=output_path.parent, delete=False
        ) as target:
            temp_path = Path(target.name)
            writer = csv.DictWriter(target, fieldnames=["document_id", "sentence_id", "tokens"])
            writer.writeheader()
            for row in tokenized_rows:
                writer.writerow({
                    "document_id": row["document_id"],
                    "sentence_id": row["sentence_id"],
                    "tokens": json.dumps(row["tokens"], ensure_ascii=False),
                })
        os.replace(temp_path, output_path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    print(f"Tokenized {len(tokenized_rows)} sentences to {output_path}")

    if args.annotation_output is not None:
        ann_path = resolve(args.annotation_output)
        ann_rows = write_annotation_csv(tokenized_rows, ann_path, allow_regenerate=args.allow_regenerate)
        print(f"Prepared {ann_rows} annotation rows to {ann_path}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
