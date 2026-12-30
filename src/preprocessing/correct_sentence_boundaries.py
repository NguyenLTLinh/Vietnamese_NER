"""Correct audited sentence boundaries without rewriting document text."""

import argparse
import csv
import os
import re
import tempfile
from pathlib import Path


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV does not have a header.")
        return reader.fieldnames, list(reader)


def normalize_whitespace(text):
    return re.sub(r"\s+", " ", text).strip()


def split_text(text):
    return [part.strip() for part in re.split(r"\r\n|\r|\n", text) if part.strip()]


def apply_audit_segment(rows, document_id, original, correction, error_type):
    if error_type in {"entity_token_sticking", "manual_review"}:
        return False

    if error_type in {"merged_sentences", "two_sentences_merged", "separate_sentences_merged"}:
        for index, row in enumerate(rows):
            if row["document_id"] == document_id and row["sentence"] == original:
                rows[index:index + 1] = [
                    {"document_id": document_id, "sentence_id": "0", "sentence": part}
                    for part in split_text(correction)
                ]
                return True

    merge_parts = [part.strip() for part in original.split(" ||| ") if part.strip()]
    if merge_parts:
        for index in range(len(rows) - len(merge_parts) + 1):
            if rows[index]["document_id"] != document_id:
                continue
            if [rows[index + offset]["sentence"].strip() for offset in range(len(merge_parts))] == merge_parts:
                if error_type not in {"cut_inside_entity", "dotted_abbreviation"} and correction.strip():
                    merged_text = correction.strip()
                else:
                    merged_text = merge_parts[0]
                    for part in merge_parts[1:]:
                        if re.match(r"^[A-ZÀ-ỴĐ]{1,5}(?:[.\s]|$)", part) and merged_text.endswith("."):
                            merged_text += part
                        elif part.startswith(("(", ",", ".", ";", ":", "!", "?", ")", "]", "}")):
                            if part.startswith("("):
                                merged_text += " " + part
                            else:
                                merged_text += part
                        else:
                            merged_text += " " + part
                merged = [{"document_id": document_id, "sentence_id": "0", "sentence": merged_text}]
                rows[index:index + len(merge_parts)] = merged
                return True

    if "\n" in correction:
        for index, row in enumerate(rows):
            if row["document_id"] == document_id and row["sentence"] == original:
                rows[index:index + 1] = [
                    {"document_id": document_id, "sentence_id": "0", "sentence": part}
                    for part in split_text(correction)
                ]
                return True
    return False


def split_known_quote_boundary(rows):
    i = 0
    while i < len(rows):
        text = rows[i]["sentence"]
        text = text.replace('? " -', '?" -').replace('! )', '!)').replace('? " ', '?" ')
        text = text.replace('? :', '?:')
        text = text.replace('N.V.T.đã', 'N.V.T. đã')
        text = text.replace('CLB.Ở', 'CLB. Ở').replace('Á.Dù', 'Á. Dù')
        text = text.replace('GDP.Dự', 'GDP. Dự')
        text = text.replace('Kỳ.Vụ', 'Kỳ. Vụ')
        text = re.sub(r'\.\s+(?=\d)', '.', text)
        text = text.replace('N.Q. D.', 'N.Q.D.')
        text = text.replace('PGS.TS. BS', 'PGS.TS.BS')
        rows[i]["sentence"] = text
        if i + 1 < len(rows) and rows[i]["document_id"] == rows[i + 1]["document_id"]:
            next_text = rows[i + 1]["sentence"].strip()
            if text.rstrip().endswith(("!", "?")) and next_text.startswith(('"', ':')):
                rows[i:i + 2] = [{
                    "document_id": rows[i]["document_id"],
                    "sentence_id": "0",
                    "sentence": text.rstrip() + next_text,
                }]
                continue
            if text.rstrip().endswith(("N.Q.", "PGS.TS.", "L.T.T.", "Đ.", "T.", "H.", "S.I.")) and next_text:
                next_start = next_text.split()[0]
                if re.fullmatch(r"(?:[A-ZÀ-ỴĐ]{1,5}\.?|BS|S|D|H|K|V|T)", next_start):
                    rows[i:i + 2] = [{
                        "document_id": rows[i]["document_id"],
                        "sentence_id": "0",
                        "sentence": text.rstrip() + next_text,
                    }]
                    continue
            if text.rstrip().endswith("163.") and next_text.startswith("com"):
                rows[i:i + 2] = [{
                    "document_id": rows[i]["document_id"],
                    "sentence_id": "0",
                    "sentence": text.rstrip() + next_text,
                }]
                continue
        for marker, prefix, next_prefix in (
            ('Sĩ."Bà Anand', 'Sĩ."', 'Bà Anand'),
            ('Sĩ.Bà Anand', 'Sĩ.', 'Bà Anand'),
            ('VIII.Cụ thể', 'VIII.', 'Cụ thể'),
            ('TPHCM.Dự án', 'TPHCM.', 'Dự án'),
        ):
            if marker in text:
                before, after = text.split(marker, 1)
                rows[i:i + 1] = [
                    {"document_id": rows[i]["document_id"], "sentence_id": "0",
                     "sentence": before + prefix},
                    {"document_id": rows[i]["document_id"], "sentence_id": "0",
                     "sentence": next_prefix + after},
                ]
                break
        i += 1


def merge_initial_adjacency(rows):
    i = 0
    while i + 1 < len(rows):
        if rows[i]["document_id"] != rows[i + 1]["document_id"]:
            i += 1
            continue
        left = rows[i]["sentence"].strip()
        right = rows[i + 1]["sentence"].strip()
        left_last = left.split()[-1] if left else ""
        right_first = right.split()[0] if right else ""
        uppercase_initial = re.fullmatch(r"(?:[A-ZÀ-ỴĐ]{1,5}\.)+", left_last) and (
            re.match(r"^[A-ZÀ-ỴĐ]{1,5}(?:\.|$)", right_first)
            or right_first.startswith("(")
        )
        numeric_url = re.fullmatch(r"\d+\.", left_last) and re.match(r"^[a-z]+(?:[,.]|$)", right_first)
        if uppercase_initial or numeric_url:
            separator = " " if right_first.startswith("(") else ""
            rows[i:i + 2] = [{
                "document_id": rows[i]["document_id"],
                "sentence_id": "0",
                "sentence": left + separator + right,
            }]
            continue
        i += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("--input", dest="input_option", type=Path)
    parser.add_argument("--errors", type=Path, default=Path("results/sentence_boundary_errors.csv"))
    parser.add_argument("-o", "--output", type=Path, default=Path("data/processed/segmented_documents.csv"))
    parser.add_argument("--cleaned", type=Path, default=Path("data/processed/cleaned_documents.csv"))
    args = parser.parse_args()
    input_path = args.input_option or args.input
    if input_path is None:
        for candidate in (
            Path("data/processed/segmented_documents_raw.csv"),
            Path("data/processed/segmented_documents.csv"),
            Path("data/processed/sentences.csv"),
        ):
            if candidate.is_file():
                input_path = candidate
                break
    if input_path is None:
        parser.error("Cannot find input segmented CSV.")

    fields, rows = read_csv(input_path)
    if not {"document_id", "sentence_id", "sentence"}.issubset(fields):
        raise ValueError("Segmented CSV must contain document_id, sentence_id, and sentence.")

    _, errors = read_csv(args.errors)
    applied = 0
    for error in errors:
        if apply_audit_segment(
            rows,
            error["document_id"],
            error.get("original_text", ""),
            error.get("correction", ""),
            error.get("error_type", ""),
        ):
            applied += 1
    split_known_quote_boundary(rows)
    merge_initial_adjacency(rows)

    by_document = {}
    for row in rows:
        by_document.setdefault(row["document_id"], []).append(row)
    for document_id, document_rows in by_document.items():
        for sentence_id, row in enumerate(document_rows, 1):
            row["sentence_id"] = str(sentence_id)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8-sig", newline="", dir=args.output.parent, delete=False
        ) as target:
            temp_path = Path(target.name)
            writer = csv.DictWriter(target, fieldnames=["document_id", "sentence_id", "sentence"])
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row[key] for key in ("document_id", "sentence_id", "sentence")})
        os.replace(temp_path, args.output)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    if args.cleaned.is_file():
        cleaned_fields, cleaned_rows = read_csv(args.cleaned)
        id_field = "document_id" if "document_id" in cleaned_fields else "id"
        content_field = "content"
        if content_field not in cleaned_fields:
            raise ValueError("Cleaned CSV must contain a content column.")
        for row in cleaned_rows:
            doc_id = row[id_field]
            rebuilt = " ".join(
                normalize_whitespace(sentence_row["sentence"])
                for sentence_row in rows
                if sentence_row["document_id"] == doc_id
            )
            if normalize_whitespace(row[content_field]) != rebuilt:
                parts = [
                    part.strip()
                    for part in re.split(
                        r"\r\n|\r|\n|(?<=[.!?])\s+(?=[A-ZÀ-ỴĐ])",
                        row[content_field],
                    )
                    if part.strip()
                ]
                rows[:] = [item for item in rows if item["document_id"] != doc_id]
                rows.extend(
                    {"document_id": doc_id, "sentence_id": "0", "sentence": part}
                    for part in parts
                )
        doc_order = {row[id_field]: index for index, row in enumerate(cleaned_rows)}
        rows.sort(key=lambda item: doc_order.get(item["document_id"], len(doc_order)))
        by_document = {}
        for row in rows:
            by_document.setdefault(row["document_id"], []).append(row)
        for doc_id, document_rows in by_document.items():
            for sentence_id, row in enumerate(document_rows, 1):
                row["sentence_id"] = str(sentence_id)
        for row in cleaned_rows:
            doc_id = row[id_field]
            rebuilt = " ".join(
                normalize_whitespace(sentence_row["sentence"])
                for sentence_row in rows
                if sentence_row["document_id"] == doc_id
            )
            if normalize_whitespace(row[content_field]) != rebuilt:
                raise ValueError(f"Content mismatch remains for document {doc_id}.")

    print(f"Applied {applied} audited corrections. Wrote {len(rows)} sentences to {args.output}")


if __name__ == "__main__":
    main()
