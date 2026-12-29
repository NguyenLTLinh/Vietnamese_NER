"""Convert segmented sentences to NFC-normalized, punctuation-aware token JSON."""

import argparse
import csv
import json
from pathlib import Path

try:
    from .text_utils import tokenize_text
except ImportError:
    from text_utils import tokenize_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("--input", dest="input_option", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("data/processed/tokenized_sentences.csv"))
    args = parser.parse_args()
    input_path = args.input_option or args.input
    if input_path is None:
        input_path = Path("data/processed/segmented_documents.csv")
    if not input_path.is_file():
        parser.error(f"Cannot find segmented CSV: {input_path}")

    with input_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not {"document_id", "sentence_id", "sentence"}.issubset(reader.fieldnames):
            raise ValueError("Segmented CSV must contain document_id, sentence_id, and sentence.")
        rows = list(reader)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=["document_id", "sentence_id", "tokens"])
        writer.writeheader()
        for row in rows:
            tokens = tokenize_text(row["sentence"])
            writer.writerow({
                "document_id": row["document_id"],
                "sentence_id": row["sentence_id"],
                "tokens": json.dumps(tokens, ensure_ascii=False),
            })
    print(f"Tokenized {len(rows)} sentences to {args.output}")


if __name__ == "__main__":
    main()
