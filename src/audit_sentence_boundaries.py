"""Audit sentence boundaries for Vietnamese news documents."""

import argparse
import csv
import re
from pathlib import Path


INITIAL_TOKEN = re.compile(r"(?:^|[ \t])(?:[A-ZÀ-ỴĐ]{1,5}\.)+(?=$|[ \t])")
DOTTED_INITIAL = re.compile(r"^(?:[A-ZÀ-ỴĐ]{1,5}\.)+[A-ZÀ-ỴĐ]{1,5}?$")
UNDERSCORE_TOKEN = re.compile(r"(?:^|[ \t])\S*_\S*(?=$|[ \t])")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV does not have a header.")
        return reader.fieldnames, list(reader)


def find_default(paths):
    for path in paths:
        if path.is_file():
            return path
    raise FileNotFoundError("Cannot find segmented_documents_raw CSV.")


def looks_like_initial_chain(text):
    text = text.strip()
    if not text:
        return False
    last = text.split()[-1]
    return bool(DOTTED_INITIAL.match(last) or re.fullmatch(r"[A-ZÀ-ỴĐ]\.", last))


def merge_groups(rows):
    """Return groups of adjacent rows that form one likely entity name."""
    groups = []
    i = 0
    while i < len(rows):
        if i + 1 >= len(rows) or rows[i]["document_id"] != rows[i + 1]["document_id"]:
            i += 1
            continue
        first = rows[i]["sentence"].strip()
        second = rows[i + 1]["sentence"].strip()
        if looks_like_initial_chain(first):
            next_start = second.split()[0] if second else ""
            if re.match(r"^[A-ZÀ-ỴĐ]{1,5}(?:\.|$)", next_start) or next_start.startswith("("):
                chain = [i]
                correction_parts = [first]
                j = i + 1
                while j < len(rows) and rows[j]["document_id"] == rows[i]["document_id"]:
                    correction_parts.append(rows[j]["sentence"].strip())
                    chain.append(j)
                    if j + 1 < len(rows) and rows[j + 1]["document_id"] == rows[j]["document_id"]:
                        current = rows[j]["sentence"].strip()
                        following = rows[j + 1]["sentence"].strip()
                        following_start = following.split()[0] if following else ""
                        if looks_like_initial_chain(current) and (
                            re.match(r"^[A-ZÀ-ỴĐ]{1,5}(?:\.|$)", following_start)
                            or following_start.startswith("(")
                        ):
                            j += 1
                            continue
                    break
                groups.append((chain, " ".join(correction_parts)))
                i = j + 1
                continue
        i += 1
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("--input", dest="input_option", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("results/sentence_boundary_errors.csv"))
    args = parser.parse_args()
    input_path = args.input_option or args.input
    if input_path is None:
        input_path = find_default([
            Path("data/processed/segmented_documents_raw.csv"),
            Path("data/processed/segmented_documents.csv"),
            Path("data/processed/sentences.csv"),
        ])
    if not input_path.is_file():
        parser.error(f"Cannot find input CSV: {input_path}")

    fields, rows = read_csv(input_path)
    required = {"document_id", "sentence_id", "sentence"}
    if not required.issubset(fields):
        raise ValueError("CSV must contain document_id, sentence_id, and sentence.")

    errors = []
    merge_seen = set()
    for chain, correction in merge_groups(rows):
        original = " ||| ".join(rows[index]["sentence"].strip() for index in chain)
        first = rows[chain[0]]
        errors.append({
            "document_id": first["document_id"],
            "sentence_id": first["sentence_id"],
            "error_type": "cut_inside_entity",
            "original_text": original,
            "correction": correction,
        })
        merge_seen.update(chain)

    quote_seen = set()
    i = 0
    while i < len(rows):
        if i + 1 >= len(rows) or rows[i]["document_id"] != rows[i + 1]["document_id"]:
            i += 1
            continue
        text = rows[i]["sentence"]
        closing_parenthesis = (
            text.startswith('"')
            and i + 1 < len(rows)
            and rows[i + 1]["document_id"] == rows[i]["document_id"]
            and rows[i + 1]["sentence"].strip().startswith(")")
        )
        closing_quote = (
            text.rstrip().endswith(("!", "?", "."))
            and i + 1 < len(rows)
            and rows[i + 1]["document_id"] == rows[i]["document_id"]
            and rows[i + 1]["sentence"].strip().startswith('"')
        )
        exact_close = {'"', '".', '"!', '"?'}
        if (
            text.count('"') % 2 == 1
            and (closing_parenthesis or closing_quote or any(
                j < len(rows)
                and rows[j]["document_id"] == rows[i]["document_id"]
                and rows[j]["sentence"].strip() in exact_close
                for j in range(i + 1, min(i + 4, len(rows)))
            ))
        ):
            chain = [i]
            j = i + 1
            combined = text.strip()
            while j < len(rows) and rows[j]["document_id"] == rows[i]["document_id"]:
                chain.append(j)
                following = rows[j]["sentence"].strip()
                separator = "" if following.startswith((',', '.', ';', ':', '!', '?', ')', ']', '}', '"')) else " "
                combined = f"{combined}{separator}{following}".strip()
                if combined.count('"') % 2 == 0:
                    break
                j += 1
            if len(chain) > 1:
                original = " ||| ".join(rows[index]["sentence"].strip() for index in chain)
                errors.append({
                    "document_id": rows[i]["document_id"],
                    "sentence_id": rows[i]["sentence_id"],
                    "error_type": "merged_sentences",
                    "original_text": original,
                    "correction": combined,
                })
                quote_seen.update(chain)
                i = j + 1
                continue
        i += 1

    for row in rows:
        text = row["sentence"]
        if "\n" in text or "\r" in text:
            parts = [part.strip() for part in re.split(r"\r\n|\r|\n", text) if part.strip()]
            if len(parts) > 1:
                errors.append({
                    "document_id": row["document_id"],
                    "sentence_id": row["sentence_id"],
                    "error_type": "merged_sentences",
                    "original_text": text,
                    "correction": "\n".join(parts),
                })

        if UNDERSCORE_TOKEN.search(text):
            for token in re.findall(r"\S*_+\S*", text):
                if "_" in token:
                    errors.append({
                        "document_id": row["document_id"],
                        "sentence_id": row["sentence_id"],
                        "error_type": "entity_token_sticking",
                        "original_text": token,
                        "correction": "Review whether underscore belongs to entity or tokenization; do not alter sentence segmentation automatically.",
                    })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "document_id", "sentence_id", "error_type", "original_text", "correction"
        ])
        writer.writeheader()
        writer.writerows(errors)
    print(f"Audited {len(rows)} segments from {len(set(r['document_id'] for r in rows))} documents.")
    print(f"Found {len(errors)} suspicious boundaries. Output: {args.output}")


if __name__ == "__main__":
    main()
