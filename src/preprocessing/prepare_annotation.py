"""Create an annotation table using the shared NFC punctuation-aware tokenizer."""

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

try:
    from .text_utils import tokenize_text
except ImportError:
    from text_utils import tokenize_text


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV does not have a header.")
        return reader.fieldnames, list(reader)


def split_punctuation(token):
    """Tokenize a string with the shared NFC, punctuation-aware tokenizer."""
    return tokenize_text(token)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("--input", dest="input_option", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("data/annotation/ner_annotation.csv"))
    parser.add_argument("--allow-regenerate", action="store_true")
    args = parser.parse_args()
    input_path = args.input_option or args.input or Path("data/processed/tokenized_sentences.csv")
    if not input_path.is_file():
        parser.error(f"Cannot find tokenized CSV: {input_path}")
    if input_path.resolve() == args.output.resolve():
        parser.error("Input and output must be different files.")

    fields, rows = read_csv(input_path)
    if not {"document_id", "sentence_id", "tokens"}.issubset(fields):
        raise ValueError("Tokenized CSV must contain document_id, sentence_id, and tokens.")

    if args.output.is_file() and not args.allow_regenerate:
        _, existing = read_csv(args.output)
        if any(row.get("label", "").strip() for row in existing):
            raise FileExistsError(f"Refusing to overwrite labeled annotation file: {args.output}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="",
                                         dir=args.output.parent, delete=False) as target:
            temp_path = Path(target.name)
            writer = csv.DictWriter(target, fieldnames=["document_id", "sentence_id", "token_id", "token", "label"])
            writer.writeheader()
            for row in rows:
                tokens = json.loads(row["tokens"])
                if not isinstance(tokens, list) or not all(isinstance(token, str) for token in tokens):
                    raise ValueError("The tokens column must contain a JSON array of strings.")
                split_tokens = [part for token in tokens for part in split_punctuation(token)]
                for token_id, token in enumerate(split_tokens, 1):
                    writer.writerow({"document_id": row["document_id"], "sentence_id": row["sentence_id"],
                                     "token_id": token_id, "token": token, "label": ""})
                    count += 1
        os.replace(temp_path, args.output)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    print(f"Prepared {count} annotation rows to {args.output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

