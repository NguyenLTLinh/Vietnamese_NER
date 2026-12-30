"""Unified raw-data preprocessing pipeline for Vietnamese NER.

Covers:
1. Unicode NFC normalization & punctuation-aware tokenization (`tokenize_text`)
2. Document cleaning (`clean`)
3. Vietnamese sentence segmentation with URL/abbreviation/quote protection (`segment`)
4. Sentence tokenization (`tokenize`)
5. BIO annotation table generation (`annotation`)
6. Document-level train/valid/test split & train-only Word2Vec corpus (`corpus`)
7. End-to-end pipeline (`all`)
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]

SPACES = str.maketrans({
    "\u00a0": " ",
    "\u202f": " ",
    "\u200b": "",
    "\ufeff": "",
})

# Keep URLs, ellipses, plates/dates/numbers, dotted abbreviations (TP.HCM, TS.BS),
# single-letter person initials (H., Đ.), hyphenated abbreviations (PGS-TS-BS),
# slashed units (đồng/lượng), and underscores while separating surrounding punctuation.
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

PHOTO_RE = re.compile(
    r"(?:Ảnh(?:\s+minh\s+họa|\s+cắt\s+từ\s+clip)?|Nguồn(?:\s+ảnh)?|Video)\s*:",
    re.I,
)
MEDIA_LINE_RE = re.compile(r"^(?:Ảnh\s+cắt\s+từ\s+(?:clip|video)|Video\s*:.*)$", re.I)
UI_LINE_RE = re.compile(r"(?:Đọc tiếp|Xem thêm|Bình luận|Chia sẻ|Quảng cáo)", re.I)

# Patterns protected from erroneous sentence splitting (URLs, domains, dotted abbrev/initials)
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


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def normalize_nfc(text: str) -> str:
    """Normalize whitespace characters and convert Unicode text to NFC."""
    return unicodedata.normalize("NFC", text.translate(SPACES))


def normalize_line(text: str) -> str:
    """Normalize a single line to NFC with collapsed ASCII spaces/tabs."""
    return re.sub(r"[ \t]+", " ", normalize_nfc(text)).strip()


def tokenize_text(text: str) -> List[str]:
    """Tokenize NFC-normalized Vietnamese text consistently across the pipeline."""
    return TOKEN_RE.findall(normalize_nfc(text))


def read_csv(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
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


# ---------------------------------------------------------------------------
# Step 1: Clean raw documents
# ---------------------------------------------------------------------------

def clean_content(value: str) -> Tuple[str, List[Tuple[int, str]]]:
    kept, removed = [], []
    for number, raw_line in enumerate(re.split(r"\r\n|\r|\n", normalize_nfc(value)), 1):
        line = normalize_line(raw_line)
        if not line:
            continue
        if PHOTO_RE.search(line) or MEDIA_LINE_RE.fullmatch(line) or UI_LINE_RE.fullmatch(line):
            removed.append((number, line))
        else:
            kept.append(line)
    return "\n".join(kept), removed


def run_clean(input_path: Path, output_path: Path, report_path: Optional[Path] = None) -> dict:
    if not input_path.is_file():
        raise FileNotFoundError(f"Cannot find raw CSV: {input_path}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Output path must differ from input path.")

    fields, rows = read_csv(input_path)
    if "content" not in fields:
        raise ValueError("Raw CSV must contain a 'content' column.")

    removed, empty = [], []
    for row in rows:
        if None in row or any(v is None for v in row.values()):
            raise ValueError("CSV contains a row with an unexpected number of fields.")
        doc_id = row.get("id", "")
        content, deleted = clean_content(row["content"])
        removed.extend((doc_id, num, line) for num, line in deleted)
        for field in fields:
            row[field] = content if field == "content" else normalize_line(row[field])
        if not content:
            empty.append(doc_id)

    write_csv_atomic(output_path, fields, rows)

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Báo cáo làm sạch dữ liệu",
            "",
            f"- Nguồn: `{display_path(input_path)}`",
            f"- Số tài liệu: {len(rows)}",
            f"- Dòng nhiễu đã bỏ: {len(removed)}",
            f"- Tài liệu có content rỗng: {empty}",
        ]
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {"documents": len(rows), "removed_lines": len(removed), "empty_documents": len(empty)}


# ---------------------------------------------------------------------------
# Step 2: Segment sentences (with URL, abbreviation & quote protection + validation)
# ---------------------------------------------------------------------------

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
            # Merge dangling closing quotes/punctuation or split dotted initials back
            if restored and (
                DANGLING_CLOSE_RE.fullmatch(part)
                or (
                    restored[-1].count('"') % 2 == 1
                    and part.startswith(('"', ")", "”"))
                )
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


def _norm_for_compare(text: str) -> str:
    value = re.sub(r"\s+", " ", normalize_nfc(text)).strip()
    value = re.sub(r"\s*([,.;:!?])\s*", r"\1 ", value)
    return re.sub(r"\s+", " ", value).strip()


def validate_segments(
    cleaned_rows: Sequence[Dict[str, str]],
    segment_rows: Sequence[Dict[str, object]],
    id_field: str,
) -> dict:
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
        if _norm_for_compare(row["content"])
        != _norm_for_compare(" ".join(str(r["sentence"]) for r in by_doc.get(row[id_field].strip(), [])))
    ]
    newline_errors = sum(
        1 for r in segment_rows if "\n" in str(r["sentence"]) or "\r" in str(r["sentence"])
    )
    broken_urls = sum(
        1 for r in segment_rows if BROKEN_URL_RE.fullmatch(str(r["sentence"]).strip())
    )
    return {
        "document_count_ok": cleaned_ids == segment_ids,
        "sentence_count": len(segment_rows),
        "sentence_id_continuous": ids_continuous,
        "content_mismatches": mismatches,
        "newline_errors": newline_errors,
        "broken_url_fragments": broken_urls,
        "passed": (
            cleaned_ids == segment_ids
            and ids_continuous
            and not mismatches
            and newline_errors == 0
            and broken_urls == 0
        ),
    }


def run_segment(
    input_path: Path,
    output_path: Path,
    report_path: Optional[Path] = None,
) -> dict:
    if not input_path.is_file():
        raise FileNotFoundError(f"Cannot find cleaned CSV: {input_path}")
    fields, cleaned_rows = read_csv(input_path)
    id_field = "document_id" if "document_id" in fields else "id"
    if id_field not in fields or "content" not in fields:
        raise ValueError("Cleaned CSV must contain id/document_id and content.")

    seen_ids = set()
    segment_rows: List[Dict[str, object]] = []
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
    validation = validate_segments(cleaned_rows, segment_rows, id_field)

    if report_path is not None:
        checks = [
            ("document_count", validation["document_count_ok"], f"cleaned={len(cleaned_rows)}"),
            ("sentence_count", True, f"total={validation['sentence_count']}"),
            ("sentence_id_continuous", validation["sentence_id_continuous"], "PASS" if validation["sentence_id_continuous"] else "FAIL"),
            ("content_preserved", not validation["content_mismatches"], "PASS" if not validation["content_mismatches"] else f"mismatches={validation['content_mismatches']}"),
            ("no_embedded_newlines", validation["newline_errors"] == 0, f"found={validation['newline_errors']}"),
            ("broken_url_fragments", validation["broken_url_fragments"] == 0, f"found={validation['broken_url_fragments']}"),
            ("validation", validation["passed"], "sentence segmentation validation"),
        ]
        write_csv_atomic(
            report_path,
            ["check", "status", "details"],
            [{"check": name, "status": "PASS" if ok else "FAIL", "details": det} for name, ok, det in checks],
        )

    return validation


# ---------------------------------------------------------------------------
# Step 3: Tokenize segmented sentences
# ---------------------------------------------------------------------------

def run_tokenize(input_path: Path, output_path: Path) -> dict:
    if not input_path.is_file():
        raise FileNotFoundError(f"Cannot find segmented CSV: {input_path}")
    fields, rows = read_csv(input_path)
    if not {"document_id", "sentence_id", "sentence"}.issubset(fields):
        raise ValueError("Segmented CSV must contain document_id, sentence_id, and sentence.")

    out_rows = []
    token_count = 0
    for row in rows:
        tokens = tokenize_text(row["sentence"])
        token_count += len(tokens)
        out_rows.append({
            "document_id": row["document_id"],
            "sentence_id": row["sentence_id"],
            "tokens": json.dumps(tokens, ensure_ascii=False),
        })
    write_csv_atomic(output_path, ["document_id", "sentence_id", "tokens"], out_rows)
    return {"sentences": len(out_rows), "tokens": token_count}


# ---------------------------------------------------------------------------
# Step 4: Prepare annotation CSV (BIO table)
# ---------------------------------------------------------------------------

def run_annotation(input_path: Path, output_path: Path, allow_regenerate: bool = False) -> dict:
    if not input_path.is_file():
        raise FileNotFoundError(f"Cannot find tokenized CSV: {input_path}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output must be different files.")

    fields, rows = read_csv(input_path)
    if not {"document_id", "sentence_id", "tokens"}.issubset(fields):
        raise ValueError("Tokenized CSV must contain document_id, sentence_id, and tokens.")

    if output_path.is_file() and not allow_regenerate:
        _, existing = read_csv(output_path)
        if any((r.get("label") or "").strip() for r in existing):
            raise FileExistsError(f"Refusing to overwrite labeled annotation file: {output_path}")

    out_rows = []
    for row in rows:
        tokens = json.loads(row["tokens"])
        if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
            raise ValueError("The tokens column must contain a JSON array of strings.")
        for token_id, token in enumerate(tokens, 1):
            out_rows.append({
                "document_id": row["document_id"],
                "sentence_id": row["sentence_id"],
                "token_id": token_id,
                "token": token,
                "label": "",
            })
    write_csv_atomic(output_path, ["document_id", "sentence_id", "token_id", "token", "label"], out_rows)
    return {"annotation_rows": len(out_rows)}


# ---------------------------------------------------------------------------
# Step 5: Document-level split & train-only Word2Vec corpus
# ---------------------------------------------------------------------------

def split_document_ids(
    document_ids: Sequence[str],
    train_ratio: float = 0.8,
    valid_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, List[str]]:
    if train_ratio <= 0 or valid_ratio < 0 or train_ratio + valid_ratio >= 1:
        raise ValueError("Ratios must be non-negative and sum to less than 1, with train_ratio > 0.")
    shuffled = sorted(
        document_ids,
        key=lambda doc_id: hashlib.sha256(f"{seed}:{doc_id}".encode("utf-8")).digest(),
    )
    train_end = int(len(shuffled) * train_ratio)
    valid_end = train_end + int(len(shuffled) * valid_ratio)
    return {
        "train": shuffled[:train_end],
        "valid": shuffled[train_end:valid_end],
        "test": shuffled[valid_end:],
    }


def run_corpus(
    cleaned_path: Path,
    segmented_path: Path,
    tokenized_path: Path,
    output_dir: Path,
    split_dir: Path,
    train_ratio: float = 0.8,
    valid_ratio: float = 0.1,
    seed: int = 42,
) -> dict:
    for path in (cleaned_path, segmented_path, tokenized_path):
        if not path.is_file():
            raise FileNotFoundError(f"Cannot find input CSV: {path}")

    cleaned_fields, cleaned_rows = read_csv(cleaned_path)
    segmented_fields, segmented_rows = read_csv(segmented_path)
    tokenized_fields, tokenized_rows = read_csv(tokenized_path)

    id_field = "document_id" if "document_id" in cleaned_fields else "id"
    if id_field not in cleaned_fields:
        raise ValueError("Cleaned CSV must contain document_id or id.")
    if not {"document_id", "sentence_id", "sentence"}.issubset(segmented_fields):
        raise ValueError("Segmented CSV must contain document_id, sentence_id, and sentence.")
    if not {"document_id", "sentence_id", "tokens"}.issubset(tokenized_fields):
        raise ValueError("Tokenized CSV must contain document_id, sentence_id, and tokens.")

    document_ids = [row[id_field].strip() for row in cleaned_rows]
    if not all(document_ids) or len(document_ids) != len(set(document_ids)):
        raise ValueError("Cleaned CSV document IDs must be non-empty and unique.")
    known_ids = set(document_ids)
    if {r["document_id"] for r in segmented_rows} != known_ids or {r["document_id"] for r in tokenized_rows} != known_ids:
        raise ValueError("Document IDs in cleaned, segmented, and tokenized CSVs do not match.")
    if [(r["document_id"], r["sentence_id"]) for r in segmented_rows] != [(r["document_id"], r["sentence_id"]) for r in tokenized_rows]:
        raise ValueError("Segmented and tokenized CSV sentence rows or order do not match.")

    splits = split_document_ids(document_ids, train_ratio, valid_ratio, seed)
    assignment = {doc_id: sp for sp, ids in splits.items() for doc_id in ids}

    write_csv_atomic(
        split_dir / "document_splits.csv",
        ["document_id", "split"],
        [{"document_id": doc_id, "split": assignment[doc_id]} for doc_id in document_ids],
    )

    for sp, ids in splits.items():
        id_file = split_dir / f"{sp}_document_ids.txt"
        id_file.parent.mkdir(parents=True, exist_ok=True)
        id_file.write_text("".join(f"{doc_id}\n" for doc_id in ids), encoding="utf-8")
        id_set = set(ids)
        write_csv_atomic(
            output_dir / f"{sp}_tokenized_sentences.csv",
            tokenized_fields,
            [r for r in tokenized_rows if r["document_id"] in id_set],
        )

    train_ids = set(splits["train"])
    corpus_lines: List[str] = []
    for row in tokenized_rows:
        if row["document_id"] not in train_ids:
            continue
        tokens = json.loads(row["tokens"])
        if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
            raise ValueError(f"Invalid token list at doc {row['document_id']}, sent {row['sentence_id']}.")
        if any(not t or any(ch.isspace() for ch in t) for t in tokens):
            raise ValueError("Tokens must be non-empty and cannot contain whitespace.")
        corpus_lines.append(" ".join(tokens))

    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = output_dir / "corpus_w2v.txt"
    with corpus_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(corpus_lines) + "\n")

    stats = {
        "seed": seed,
        "ratios": {
            "train": train_ratio,
            "valid": valid_ratio,
            "test": round(1 - train_ratio - valid_ratio, 10),
        },
        "documents": {sp: len(ids) for sp, ids in splits.items()},
        "sentences": {sp: sum(1 for r in tokenized_rows if assignment[r["document_id"]] == sp) for sp in splits},
        "tokens": {
            sp: sum(len(json.loads(r["tokens"])) for r in tokenized_rows if assignment[r["document_id"]] == sp)
            for sp in splits
        },
        "corpus_file": display_path(corpus_path),
        "split_manifest": display_path(split_dir / "document_splits.csv"),
    }
    (output_dir / "corpus_w2v_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_clean = sub.add_parser("clean", help="Clean raw news CSV and normalize to NFC.")
    p_clean.add_argument("--input", type=Path, default=Path("data/raw/raw_documents.csv"))
    p_clean.add_argument("--output", type=Path, default=Path("data/processed/cleaned_documents.csv"))
    p_clean.add_argument("--report", type=Path, default=None)

    p_seg = sub.add_parser("segment", help="Segment cleaned documents into validated sentences.")
    p_seg.add_argument("--input", type=Path, default=Path("data/processed/cleaned_documents.csv"))
    p_seg.add_argument("--output", type=Path, default=Path("data/processed/segmented_documents.csv"))
    p_seg.add_argument("--report", type=Path, default=Path("results/sentence_segmentation_report.csv"))

    p_tok = sub.add_parser("tokenize", help="Tokenize segmented sentences into token JSON.")
    p_tok.add_argument("--input", type=Path, default=Path("data/processed/segmented_documents.csv"))
    p_tok.add_argument("--output", type=Path, default=Path("data/processed/tokenized_sentences.csv"))

    p_ann = sub.add_parser("annotation", help="Create empty BIO annotation table from tokenized sentences.")
    p_ann.add_argument("--input", type=Path, default=Path("data/processed/tokenized_sentences.csv"))
    p_ann.add_argument("--output", type=Path, default=Path("data/annotation/ner_annotation.csv"))
    p_ann.add_argument("--allow-regenerate", action="store_true")

    p_cor = sub.add_parser("corpus", help="Split documents and build train-only Word2Vec corpus.")
    p_cor.add_argument("--cleaned", type=Path, default=Path("data/processed/cleaned_documents.csv"))
    p_cor.add_argument("--segmented", type=Path, default=Path("data/processed/segmented_documents.csv"))
    p_cor.add_argument("--tokenized", type=Path, default=Path("data/processed/tokenized_sentences.csv"))
    p_cor.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    p_cor.add_argument("--split-dir", type=Path, default=Path("data/splits"))
    p_cor.add_argument("--train-ratio", type=float, default=0.8)
    p_cor.add_argument("--valid-ratio", type=float, default=0.1)
    p_cor.add_argument("--seed", type=int, default=42)

    p_all = sub.add_parser("all", help="Run the full preprocessing pipeline end-to-end.")
    p_all.add_argument("--raw", type=Path, default=Path("data/raw/raw_documents.csv"))
    p_all.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    p_all.add_argument("--split-dir", type=Path, default=Path("data/splits"))
    p_all.add_argument("--annotation", type=Path, default=Path("data/annotation/ner_annotation.csv"))
    p_all.add_argument("--seg-report", type=Path, default=Path("results/sentence_segmentation_report.csv"))
    p_all.add_argument("--from-segmented", action="store_true",
                       help="Keep existing cleaned/segmented CSVs and only run tokenize + corpus.")
    p_all.add_argument("--skip-annotation", action="store_true",
                       help="Skip regenerating ner_annotation.csv.")
    p_all.add_argument("--train-ratio", type=float, default=0.8)
    p_all.add_argument("--valid-ratio", type=float, default=0.1)
    p_all.add_argument("--seed", type=int, default=42)

    return parser


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = build_parser().parse_args()
    if args.command == "clean":
        res = run_clean(resolve(args.input), resolve(args.output), resolve(args.report) if args.report else None)
    elif args.command == "segment":
        res = run_segment(resolve(args.input), resolve(args.output), resolve(args.report) if args.report else None)
    elif args.command == "tokenize":
        res = run_tokenize(resolve(args.input), resolve(args.output))
    elif args.command == "annotation":
        res = run_annotation(resolve(args.input), resolve(args.output), allow_regenerate=args.allow_regenerate)
    elif args.command == "corpus":
        res = run_corpus(
            resolve(args.cleaned), resolve(args.segmented), resolve(args.tokenized),
            resolve(args.output_dir), resolve(args.split_dir),
            args.train_ratio, args.valid_ratio, args.seed,
        )
    else:  # all
        pdir = resolve(args.processed_dir)
        sdir = resolve(args.split_dir)
        cleaned = pdir / "cleaned_documents.csv"
        segmented = pdir / "segmented_documents.csv"
        tokenized = pdir / "tokenized_sentences.csv"
        res = {}
        if not args.from_segmented:
            res["clean"] = run_clean(resolve(args.raw), cleaned)
            res["segment"] = run_segment(cleaned, segmented, resolve(args.seg_report))
        res["tokenize"] = run_tokenize(segmented, tokenized)
        if not args.skip_annotation and not args.from_segmented:
            res["annotation"] = run_annotation(tokenized, resolve(args.annotation))
        res["corpus"] = run_corpus(
            cleaned, segmented, tokenized, pdir, sdir,
            args.train_ratio, args.valid_ratio, args.seed,
        )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
