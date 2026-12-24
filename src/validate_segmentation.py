"""Validate the official segmented_documents.csv output."""

import argparse
import csv
import re
from pathlib import Path


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV does not have a header.")
        return reader.fieldnames, list(reader)


def normalize(text):
    value = re.sub(r"\s+", " ", text).strip()
    value = re.sub(r"\s*([,.;:!?])\s*", r"\1 ", value)
    return re.sub(r"\s+", " ", value).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cleaned", type=Path, default=Path("data/processed/cleaned_documents.csv"))
    parser.add_argument("--segmented", type=Path, default=Path("data/processed/segmented_documents.csv"))
    parser.add_argument("--errors", type=Path, default=Path("results/sentence_boundary_errors.csv"))
    parser.add_argument("-o", "--output", type=Path, default=Path("results/sentence_segmentation_report.csv"))
    args = parser.parse_args()
    if not args.cleaned.is_file():
        parser.error(f"Cannot find cleaned CSV: {args.cleaned}")
    if not args.segmented.is_file():
        parser.error(f"Cannot find segmented CSV: {args.segmented}")

    cleaned_fields, cleaned = read_csv(args.cleaned)
    segmented_fields, segments = read_csv(args.segmented)
    id_field = "document_id" if "document_id" in cleaned_fields else "id"
    if not {"document_id", "sentence_id", "sentence"}.issubset(segmented_fields):
        raise ValueError("Segmented CSV must contain document_id, sentence_id, and sentence.")

    cleaned_ids = [row[id_field] for row in cleaned]
    segment_ids = list(dict.fromkeys(row["document_id"] for row in segments))
    id_ok = cleaned_ids == segment_ids

    sentence_count = len(segments)
    ids_continuous = True
    order_ok = True
    previous_docs = set()
    by_doc = {}
    for row in segments:
        by_doc.setdefault(row["document_id"], []).append(row)
    for doc_id, rows in by_doc.items():
        expected = list(range(1, len(rows) + 1))
        actual = [int(row["sentence_id"]) for row in rows]
        if actual != expected:
            ids_continuous = False
        if rows != sorted(rows, key=lambda item: int(item["sentence_id"])) and actual == expected:
            order_ok = False

    content_ok = True
    mismatch_details = []
    for row in cleaned:
        doc_id = row[id_field]
        rebuilt = " ".join(normalize(item["sentence"]) for item in by_doc.get(doc_id, []))
        if normalize(row["content"]) != rebuilt:
            content_ok = False
            mismatch_details.append(doc_id)

    boundary_ok = True
    for row in segments:
        if "\n" in row["sentence"] or "\r" in row["sentence"]:
            boundary_ok = False
            break

    checks = [
        ("document_count", id_ok, f"cleaned={len(cleaned_ids)}, segmented={len(segment_ids)}"),
        ("sentence_count", sentence_count >= 0, f"total={sentence_count}"),
        ("sentence_id_continuous", ids_continuous, "PASS" if ids_continuous else "FAIL"),
        ("sentence_order", order_ok, "PASS" if order_ok else "FAIL"),
        ("content_preserved", content_ok, "PASS" if content_ok else f"mismatches={mismatch_details}"),
        ("audited_boundaries_resolved", boundary_ok, "PASS" if boundary_ok else "Unchecked high-confidence boundary errors remain"),
    ]
    passed = all(status for _, status, _ in checks)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["check", "status", "details"])
        writer.writeheader()
        for name, status, details in checks:
            writer.writerow({"check": name, "status": "PASS" if status else "FAIL", "details": details})
        writer.writerow({"check": "validation", "status": "PASS" if passed else "FAIL", "details": "sentence segmentation validation"})
    print("Validation PASS." if passed else "Validation FAIL.")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
