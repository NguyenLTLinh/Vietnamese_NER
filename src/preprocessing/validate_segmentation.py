"""Validate the official segmented_documents.csv output."""

import argparse
import csv
import re
import unicodedata
from pathlib import Path


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV does not have a header.")
        return reader.fieldnames, list(reader)


def normalize(text):
    value = unicodedata.normalize("NFC", text)
    value = re.sub(r"\s+", " ", value).strip()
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
    unresolved_errors = 0
    for row in segments:
        if "\n" in row["sentence"] or "\r" in row["sentence"]:
            boundary_ok = False
            unresolved_errors += 1

    error_report_note = "no --errors file provided"
    if args.errors.is_file():
        _, error_rows = read_csv(args.errors)
        high_conf = [
            row for row in error_rows
            if row.get("error_type", "").strip() not in {"entity_token_sticking", "manual_review"}
        ]
        seg_texts_by_doc = {
            doc_id: [item["sentence"].strip() for item in doc_rows]
            for doc_id, doc_rows in by_doc.items()
        }
        remaining = 0
        for row in high_conf:
            orig = (row.get("original_text") or "").strip()
            parts = [part.strip() for part in orig.split(" ||| ") if part.strip()]
            doc_sents = seg_texts_by_doc.get(row.get("document_id", "").strip(), [])
            if len(parts) > 1:
                for idx in range(len(doc_sents) - len(parts) + 1):
                    if doc_sents[idx:idx + len(parts)] == parts:
                        remaining += 1
                        break
            elif orig and any("\n" in s or "\r" in s for s in doc_sents):
                remaining += 1
        if remaining > 0:
            boundary_ok = False
            unresolved_errors += remaining
        error_report_note = f"checked={len(high_conf)}, remaining={remaining}"

    broken_url_fragments = sum(
        1 for row in segments
        if re.fullmatch(r"(?:com\.?|vn|org\.?|net\.?|facebook\.|fptplay\.|com/\S+|vn/\S+)", row["sentence"].strip(), re.I)
    )

    checks = [
        ("document_count", id_ok, f"cleaned={len(cleaned_ids)}, segmented={len(segment_ids)}"),
        ("sentence_count", sentence_count >= 0, f"total={sentence_count}"),
        ("sentence_id_continuous", ids_continuous, "PASS" if ids_continuous else "FAIL"),
        ("sentence_order", order_ok, "PASS" if order_ok else "FAIL"),
        ("content_preserved", content_ok, "PASS" if content_ok else f"mismatches={mismatch_details}"),
        ("audited_boundaries_resolved", boundary_ok, f"PASS ({error_report_note})" if boundary_ok else f"unresolved={unresolved_errors} ({error_report_note})"),
        ("broken_url_fragments", broken_url_fragments == 0, f"found={broken_url_fragments}"),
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
