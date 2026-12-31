"""Split documents into train/valid/test and build a train-only Word2Vec corpus."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def display_path(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV does not have a header: {path}")
        return reader.fieldnames, list(reader)


def write_id_list(path, document_ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{document_id}\n" for document_id in document_ids), encoding="utf-8")


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def split_fixed_document_counts(document_ids, train_count, valid_count, test_count, seed):
    """Split documents by fixed document counts, preserving a 50-document test set."""
    if train_count < 0 or valid_count < 0 or test_count < 0:
        raise ValueError("Document counts must be non-negative.")
    if len(document_ids) != train_count + valid_count + test_count:
        raise ValueError(
            f"Fixed split counts sum to {train_count + valid_count + test_count}, "
            f"but there are {len(document_ids)} documents."
        )
    shuffled = sorted(
        document_ids,
        key=lambda document_id: hashlib.sha256(
            f"{seed}:{document_id}".encode("utf-8")
        ).digest(),
    )
    train_end = train_count
    valid_end = train_end + valid_count
    return {
        "train": shuffled[:train_end],
        "valid": shuffled[train_end:valid_end],
        "test": shuffled[valid_end:],
    }


def read_split_manifest(path, known_ids):
    fields, rows = read_csv(path)
    if not {"document_id", "split"}.issubset(fields):
        raise ValueError("Split manifest must contain document_id and split.")
    assignment = {}
    for row in rows:
        document_id = row["document_id"].strip()
        split = row["split"].strip()
        if not document_id or split not in {"train", "valid", "test"}:
            raise ValueError(f"Invalid split row: {row}")
        if document_id in assignment:
            raise ValueError(f"Duplicate document_id in split manifest: {document_id}")
        assignment[document_id] = split
    manifest_ids = set(assignment)
    if manifest_ids != known_ids:
        missing = sorted(known_ids - manifest_ids)
        extra = sorted(manifest_ids - known_ids)
        raise ValueError(
            f"Split manifest does not match documents; missing={missing[:20]}, extra={extra[:20]}"
        )
    splits = {
        split: [document_id for document_id in known_ids if assignment[document_id] == split]
        for split in ("train", "valid", "test")
    }
    if len(splits["test"]) != 50:
        raise ValueError(
            f"Fixed test split must contain 50 documents, but manifest contains {len(splits['test'])}."
        )
    return splits, assignment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cleaned", type=Path, default=Path("data/processed/cleaned_documents.csv"))
    parser.add_argument("--segmented", type=Path, default=Path("data/processed/segmented_documents.csv"))
    parser.add_argument("--tokenized", type=Path, default=Path("data/processed/tokenized_sentences.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--recreate-splits", action="store_true",
                        help="Recreate splits instead of preserving the existing split manifest.")
    parser.add_argument("--train-document-count", type=int, default=128)
    parser.add_argument("--valid-document-count", type=int, default=16)
    parser.add_argument("--test-document-count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    paths = [args.cleaned, args.segmented, args.tokenized]
    paths = [path if path.is_absolute() else ROOT / path for path in paths]
    cleaned_path, segmented_path, tokenized_path = paths
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    split_dir = args.split_dir if args.split_dir.is_absolute() else ROOT / args.split_dir

    if not args.recreate_splits:
        manifest_path = split_dir / "document_splits.csv"
        if not manifest_path.is_file():
            parser.error(
                "Cannot find data/splits/document_splits.csv. "
                "Use --recreate-splits to create a fixed split manifest."
            )
    for path in paths:
        if not path.is_file():
            parser.error(f"Cannot find input CSV: {path}")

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
    segmented_ids = {row["document_id"] for row in segmented_rows}
    tokenized_ids = {row["document_id"] for row in tokenized_rows}
    if segmented_ids != known_ids or tokenized_ids != known_ids:
        raise ValueError("Document IDs in cleaned, segmented, and tokenized CSVs do not match.")
    segmented_keys = [(row["document_id"], row["sentence_id"]) for row in segmented_rows]
    tokenized_keys = [(row["document_id"], row["sentence_id"]) for row in tokenized_rows]
    if segmented_keys != tokenized_keys:
        raise ValueError("Segmented and tokenized CSV sentence rows or order do not match.")

    if args.recreate_splits:
        splits = split_fixed_document_counts(
            document_ids,
            args.train_document_count,
            args.valid_document_count,
            args.test_document_count,
            args.seed,
        )
        assignment = {document_id: split for split, ids in splits.items() for document_id in ids}
        manifest_rows = [{"document_id": document_id, "split": assignment[document_id]} for document_id in document_ids]
        write_csv(split_dir / "document_splits.csv", ["document_id", "split"], manifest_rows)
    else:
        splits, assignment = read_split_manifest(split_dir / "document_splits.csv", known_ids)

    for split, ids in splits.items():
        id_set = set(ids)
        write_id_list(split_dir / f"{split}_document_ids.txt", ids)
        rows = [row for row in tokenized_rows if row["document_id"] in id_set]
        write_csv(output_dir / f"{split}_tokenized_sentences.csv", tokenized_fields, rows)

    train_ids = set(splits["train"])
    train_rows = [row for row in tokenized_rows if row["document_id"] in train_ids]
    corpus = []
    for row in train_rows:
        tokens = json.loads(row["tokens"])
        if not isinstance(tokens, list) or not all(isinstance(token, str) for token in tokens):
            raise ValueError(f"Invalid token list at document {row['document_id']}, sentence {row['sentence_id']}.")
        if any(not token or any(char.isspace() for char in token) for token in tokens):
            raise ValueError("Tokens must be non-empty and cannot contain whitespace.")
        corpus.append(tokens)

    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = output_dir / "corpus_w2v.txt"
    with corpus_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("".join(" ".join(tokens) + "\n" for tokens in corpus))
    total_documents = len(document_ids)
    actual_ratios = {
        split: round(len(splits[split]) / total_documents, 6)
        for split in ("train", "valid", "test")
    }
    stats = {
        "seed": args.seed,
        "ratios": actual_ratios,
        "documents": {split: len(ids) for split, ids in splits.items()},
        "sentences": {split: sum(1 for row in tokenized_rows if assignment[row["document_id"]] == split)
                      for split in splits},
        "tokens": {
            split: sum(
                len(json.loads(row["tokens"]))
                for row in tokenized_rows
                if assignment[row["document_id"]] == split
            )
            for split in splits
        },
        "corpus_file": display_path(corpus_path),
        "split_manifest": display_path(split_dir / "document_splits.csv"),
    }
    (output_dir / "corpus_w2v_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
