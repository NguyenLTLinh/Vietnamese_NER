"""Segment cleaned Vietnamese documents into validated sentences using Underthesea.

Automatically protects URLs, dotted abbreviations/initials, and closing quotes from
erroneous sentence breaks, and validates document/content preservation in one step.

Run:
    python src/preprocessing/split_sentences.py
    python src/preprocessing/split_sentences.py --validate-only
"""

import argparse
import csv
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

try:
    from .tokenize_sentences import normalize_line, normalize_nfc
except ImportError:
    from tokenize_sentences import normalize_line, normalize_nfc


ROOT = Path(__file__).resolve().parents[2]

PROTECT_RE = re.compile(
    r"(?:https?://[^\s,;:!?\"')]*[^\s.,;:!?\"')]|www\.[^\s,;:!?\"')]*[^\s.,;:!?\"')])"
    r"|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:vn|com|net|org|edu|gov|io|info)(?:/[^\s,;:!?\"')]*[^\s.,;:!?\"')])?"
    r"|\b(?:PGS|GS|TS|ThS|BS|TP|Mr|Mrs|Ms|Dr|St)(?:\.(?:TS|BS|ThS|HCM))+\.?"
    r"|\b(?:[A-ZÀ-ỴĐ]\.){2,}[A-ZÀ-ỴĐ]?"
    r"|\b[A-ZÀ-ỴĐ]\.(?=\s+[a-zà-ỵđ])",
    re.UNICODE,
)
DANGLING_CLOSE_RE = re.compile(r"^[\"'”’)\]}.,;:!?]+$")
DOTTED_END_RE = re.compile(r"(?:[A-ZÀ-ỴĐ]{1,5}\.)+$")
BROKEN_URL_RE = re.compile(
    r"(?:com\.?|vn|org\.?|net\.?|facebook\.|fptplay\.|com/\S+|vn/\S+)",
    re.I,
)


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV does not have a header: {path}")
        return list(reader.fieldnames), list(reader)


def write_csv_atomic(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False
        ) as target:
            temp_path = Path(target.name)
            writer = csv.DictWriter(target, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def segment_text(content: str) -> List[str]:
    """Split Vietnamese text into clean sentences while preserving URLs and abbreviations."""
    from underthesea import sent_tokenize

    sentences: List[str] = []
    for paragraph in re.split(r"\r\n|\r|\n", normalize_nfc(content)):
        paragraph = normalize_line(paragraph)
        if not paragraph:
            continue

        placeholders: List[str] = []

        def _mask(match: re.Match) -> str:
            token = f"__PH{len(placeholders)}__"
            placeholders.append(match.group(0))
            return token

        masked = PROTECT_RE.sub(_mask, paragraph)
        parts = [p.strip() for p in sent_tokenize(masked) if p.strip()]

        restored: List[str] = []
        for part in parts:
            for idx, original in enumerate(placeholders):
                part = part.replace(f"__PH{idx}__", original)
            part = normalize_line(part)
            if not part:
                continue
            if restored and (
                DANGLING_CLOSE_RE.fullmatch(part)
                or (restored[-1].count('"') % 2 == 1 and part.startswith(('"', ")", "”")))
            ):
                restored[-1] = restored[-1] + part
            elif restored and DOTTED_END_RE.search(restored[-1].split()[-1]) and (
                re.match(r"^[A-ZÀ-ỴĐ]{1,5}(?:\.|$)", part.split()[0])
                or part.startswith("(")
            ):
                sep = " " if part.startswith("(") else ""
                restored[-1] = restored[-1] + sep + part
            else:
                restored.append(part)
        sentences.extend(restored)
    return sentences


def _norm_compare(text: str) -> str:
    value = re.sub(r"\s+", " ", normalize_nfc(text)).strip()
    value = re.sub(r"\s*([,.;:!?])\s*", r"\1 ", value)
    return re.sub(r"\s+", " ", value).strip()


def validate_segments(cleaned_rows, segment_rows, id_field: str) -> dict:
    cleaned_ids = [row[id_field].strip() for row in cleaned_rows]
    segment_ids = list(dict.fromkeys(str(row["document_id"]).strip() for row in segment_rows))
    by_doc: Dict[str, List[Dict[str, object]]] = {}
    for row in segment_rows:
        by_doc.setdefault(str(row["document_id"]).strip(), []).append(row)

    ids_continuous = all(
        [int(r["sentence_id"]) for r in doc_rows] == list(range(1, len(doc_rows) + 1))
        for doc_rows in by_doc.values()
    )
    mismatches = [
        row[id_field].strip()
        for row in cleaned_rows
        if _norm_compare(row["content"])
        != _norm_compare(" ".join(str(r["sentence"]) for r in by_doc.get(row[id_field].strip(), [])))
    ]
    newline_errors = sum(
        1 for r in segment_rows if "\n" in str(r["sentence"]) or "\r" in str(r["sentence"])
    )
    broken_urls = sum(
        1 for r in segment_rows if BROKEN_URL_RE.fullmatch(str(r["sentence"]).strip())
    )
    passed = (
        cleaned_ids == segment_ids
        and ids_continuous
        and not mismatches
        and newline_errors == 0
        and broken_urls == 0
    )
    return {
        "document_count_ok": cleaned_ids == segment_ids,
        "cleaned_count": len(cleaned_ids),
        "segmented_count": len(segment_ids),
        "sentence_count": len(segment_rows),
        "sentence_id_continuous": ids_continuous,
        "content_mismatches": mismatches,
        "newline_errors": newline_errors,
        "broken_url_fragments": broken_urls,
        "passed": passed,
    }


def write_validation_report(report_path: Path, val: dict) -> None:
    checks = [
        ("document_count", val["document_count_ok"], f"cleaned={val['cleaned_count']}, segmented={val['segmented_count']}"),
        ("sentence_count", val["sentence_count"] >= 0, f"total={val['sentence_count']}"),
        ("sentence_id_continuous", val["sentence_id_continuous"], "PASS" if val["sentence_id_continuous"] else "FAIL"),
        ("content_preserved", not val["content_mismatches"], "PASS" if not val["content_mismatches"] else f"mismatches={val['content_mismatches']}"),
        ("no_embedded_newlines", val["newline_errors"] == 0, f"found={val['newline_errors']}"),
        ("broken_url_fragments", val["broken_url_fragments"] == 0, f"found={val['broken_url_fragments']}"),
        ("validation", val["passed"], "sentence segmentation validation"),
    ]
    write_csv_atomic(
        report_path,
        ["check", "status", "details"],
        [{"check": name, "status": "PASS" if ok else "FAIL", "details": det} for name, ok, det in checks],
    )


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("--input", dest="input_option", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("data/processed/segmented_documents.csv"))
    parser.add_argument("--report", type=Path, default=None,
                        help="Optional path to save segmentation validation CSV report.")
    parser.add_argument("--validate-only", action="store_true",
                        help="Validate existing --output against --input without re-segmenting.")
    args = parser.parse_args()

    input_path = resolve(args.input_option or args.input or Path("data/processed/cleaned_documents.csv"))
    output_path = resolve(args.output)
    report_path = resolve(args.report) if args.report else None
    if not input_path.is_file():
        parser.error(f"Cannot find cleaned CSV: {input_path}")

    fields, cleaned_rows = read_csv(input_path)
    id_field = "document_id" if "document_id" in fields else "id"
    if id_field not in fields or "content" not in fields:
        raise ValueError("Cleaned CSV must contain id/document_id and content.")

    if args.validate_only:
        if not output_path.is_file():
            parser.error(f"Cannot find segmented CSV to validate: {output_path}")
        seg_fields, segment_rows = read_csv(output_path)
        if not {"document_id", "sentence_id", "sentence"}.issubset(seg_fields):
            raise ValueError("Segmented CSV must contain document_id, sentence_id, and sentence.")
    else:
        if input_path.resolve() == output_path.resolve():
            parser.error("Output path must differ from input path.")
        seen_ids = set()
        segment_rows = []
        for row in cleaned_rows:
            doc_id = (row[id_field] or "").strip()
            if not doc_id or doc_id in seen_ids:
                raise ValueError(f"Empty or duplicate document ID: {doc_id!r}")
            seen_ids.add(doc_id)
            for sentence_id, sentence in enumerate(segment_text(row["content"] or ""), 1):
                segment_rows.append({
                    "document_id": doc_id,
                    "sentence_id": str(sentence_id),
                    "sentence": sentence,
                })
        write_csv_atomic(output_path, ["document_id", "sentence_id", "sentence"], segment_rows)
        print(f"Segmented {len(cleaned_rows)} documents into {len(segment_rows)} sentences -> {output_path}")

    val = validate_segments(cleaned_rows, segment_rows, id_field)
    if report_path is not None:
        write_validation_report(report_path, val)
    print("Validation PASS." if val["passed"] else f"Validation FAIL (broken_urls={val['broken_url_fragments']}, mismatches={len(val['content_mismatches'])}).")
    if not val["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
