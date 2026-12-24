"""Create a blank-label annotation table from tokenized sentences."""

import argparse
import csv
import json
from pathlib import Path


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV does not have a header.")
        return reader.fieldnames, list(reader)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("--input", dest="input_option", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("data/annotation/ner_annotation.csv"))
    parser.add_argument("--allow-regenerate", action="store_true")
    args = parser.parse_args()
    input_path = args.input_option or args.input
    if input_path is None:
        input_path = Path("data/processed/tokenized_sentences.csv")
    if not input_path.is_file():
        parser.error(f"Cannot find tokenized CSV: {input_path}")

    fields, rows = read_csv(input_path)
    if not {"document_id", "sentence_id", "tokens"}.issubset(fields):
        raise ValueError("Tokenized CSV must contain document_id, sentence_id, and tokens.")

    if args.output.is_file() and not args.allow_regenerate:
        _, existing = read_csv(args.output)
        label_values = [row.get("label", "") for row in existing]
        if any(value != "" for value in label_values):
            raise FileExistsError(
                f"Refusing to overwrite labeled annotation file: {args.output}"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    annotation_count = 0
    with args.output.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(
            target, fieldnames=["document_id", "sentence_id", "token_id", "token", "label"]
        )
        writer.writeheader()
        for row in rows:
            tokens = json.loads(row["tokens"])
            if not isinstance(tokens, list) or not all(isinstance(token, str) for token in tokens):
                raise ValueError("The tokens column must contain a JSON array of strings.")
            for token_id, token in enumerate(tokens, 1):
                writer.writerow({
                    "document_id": row["document_id"],
                    "sentence_id": row["sentence_id"],
                    "token_id": token_id,
                    "token": token,
                    "label": "",
                })
                annotation_count += 1
    print(f"Prepared {annotation_count} annotation rows to {args.output}")


if __name__ == "__main__":
    main()
