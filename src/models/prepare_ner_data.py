"""Prepare labeled NER sentences for BiLSTM-CRF training."""

import argparse
import csv
import hashlib
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def display_path(path):
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV does not have a header: {path}")
        return reader.fieldnames, list(reader)


def read_splits(path):
    fields, rows = read_csv(path)
    if not {"document_id", "split"}.issubset(fields):
        raise ValueError("Split manifest must contain document_id and split.")
    result = {}
    for row in rows:
        document_id = row["document_id"].strip()
        split = row["split"].strip()
        if not document_id or split not in {"train", "valid", "test"}:
            raise ValueError(f"Invalid split row: {row}")
        if document_id in result:
            raise ValueError(f"Duplicate document_id in split manifest: {document_id}")
        result[document_id] = split
    return result


def create_fixed_splits(document_ids, train_count, valid_count, test_count, seed):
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
    valid_end = train_count + valid_count
    return {
        document_id: "train" if index < train_count
        else "valid" if index < valid_end
        else "test"
        for index, document_id in enumerate(shuffled)
    }


def group_annotations(rows):
    grouped = defaultdict(list)
    for row in rows:
        document_id = (row.get("document_id") or "").strip()
        sentence_id = (row.get("sentence_id") or "").strip()
        token = unicodedata.normalize("NFC", (row.get("token") or "").strip())
        label = (row.get("label") or "").strip()
        token_id = (row.get("token_id") or "").strip()
        if not document_id or not sentence_id or not token or not label:
            raise ValueError(f"Incomplete annotation row: {row}")
        grouped[(document_id, sentence_id)].append((token_id, token, label))

    sentences = {}
    for key, items in grouped.items():
        try:
            items.sort(key=lambda item: int(item[0]))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid token_id in annotation sentence {key}.") from exc
        actual_ids = [int(item[0]) for item in items]
        if actual_ids != list(range(1, len(items) + 1)):
            raise ValueError(f"token_id values are not contiguous in annotation sentence {key}.")
        sentences[key] = ([item[1] for item in items], [item[2] for item in items])
    return sentences


def pad_sequences(sequences, pad_value, dtype):
    if not sequences:
        return np.empty((0, 0), dtype=dtype)
    width = max(len(sequence) for sequence in sequences)
    output = np.full((len(sequences), width), pad_value, dtype=dtype)
    for index, sequence in enumerate(sequences):
        output[index, :len(sequence)] = np.asarray(sequence, dtype=dtype)
    return output


def prepare(args):
    annotation_path = resolve(args.annotation)
    segmented_path = resolve(args.segmented)
    vocab_path = resolve(args.vocab)
    label_path = resolve(args.label_mapping)
    embedding_path = resolve(args.embedding)
    output_path = resolve(args.output)
    split_path = resolve(args.splits)

    for path in (annotation_path, segmented_path, vocab_path, label_path, embedding_path):
        if not path.is_file():
            raise FileNotFoundError(f"Cannot find input file: {path}")

    annotation_fields, annotation_rows = read_csv(annotation_path)
    required = {"document_id", "sentence_id", "token_id", "token", "label"}
    if not required.issubset(annotation_fields):
        raise ValueError("NER annotation must contain document_id, sentence_id, token_id, token and label.")
    segmented_fields, segmented_rows = read_csv(segmented_path)
    if not {"document_id", "sentence_id", "sentence"}.issubset(segmented_fields):
        raise ValueError("Segmented documents must contain document_id, sentence_id and sentence.")

    sentences = group_annotations(annotation_rows)
    segmented_keys = {
        (row["document_id"].strip(), row["sentence_id"].strip())
        for row in segmented_rows
    }
    missing_segmented = sorted(set(sentences) - segmented_keys)
    if missing_segmented and args.strict_segmented:
        raise ValueError(
            f"{len(missing_segmented)} annotation sentences are absent from segmented_documents.csv."
        )

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    label_to_id = json.loads(label_path.read_text(encoding="utf-8"))
    if not isinstance(vocab, dict) or vocab.get("<PAD>") != 0 or vocab.get("<UNK>") != 1:
        raise ValueError("Vocabulary must map <PAD> to 0 and <UNK> to 1.")
    if not isinstance(label_to_id, dict):
        raise ValueError("Label mapping must be a JSON object.")
    embedding = np.load(embedding_path, allow_pickle=False)
    if embedding.ndim != 2 or embedding.shape[0] != len(vocab):
        raise ValueError("Embedding matrix row count must match vocabulary size.")

    unknown_labels = sorted({label for _, labels in sentences.values() for label in labels} - set(label_to_id))
    if unknown_labels:
        raise ValueError(f"Labels absent from label_mapping.json: {unknown_labels}")

    if split_path.is_file():
        document_splits = read_splits(split_path)
    else:
        if not args.create_splits:
            raise FileNotFoundError(f"Cannot find split manifest: {split_path}")
        train_count = getattr(args, "train_document_count", 128)
        valid_count = getattr(args, "valid_document_count", 16)
        test_count = getattr(args, "test_document_count", 50)
        document_splits = create_fixed_splits(
            {document_id for document_id, _ in sentences},
            train_count,
            valid_count,
            test_count,
            args.seed,
        )
        split_path.parent.mkdir(parents=True, exist_ok=True)
        with split_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["document_id", "split"])
            writer.writeheader()
            writer.writerows(
                {"document_id": document_id, "split": document_splits[document_id]}
                for document_id in sorted(document_splits)
            )

    annotation_documents = {document_id for document_id, _ in sentences}
    unknown_split_documents = sorted(document_splits.keys() - annotation_documents)
    missing_split_documents = sorted(annotation_documents - set(document_splits))
    if missing_split_documents:
        raise ValueError(f"Annotation documents absent from split manifest: {missing_split_documents[:20]}")

    split_sentences = {"train": [], "valid": [], "test": []}
    for (document_id, _), (tokens, labels) in sentences.items():
        split = document_splits.get(document_id)
        if split is None:
            raise ValueError(f"No split assigned to document_id {document_id}.")
        split_sentences[split].append((tokens, labels))

    split_counts = {split: len(items) for split, items in split_sentences.items()}
    split_documents = {
        split: len({document_id for document_id, _ in sentences if document_splits.get(document_id) == split})
        for split in split_sentences
    }

    lowercase_fallback = getattr(args, "lowercase_fallback", False)

    def lookup_token_id(token):
        if token in vocab:
            return vocab[token]
        if lowercase_fallback:
            lower = token.lower()
            if lower in vocab:
                return vocab[lower]
        return unk_id

    npz_data = {}
    lengths = {}
    oov_tokens = {}
    total_tokens = {}
    pad_id = vocab["<PAD>"]
    unk_id = vocab["<UNK>"]
    for split, items in split_sentences.items():
        token_sequences = [
            [lookup_token_id(token) for token in tokens]
            for tokens, _ in items
        ]
        oov_tokens[split] = sum(
            1 for sequence in token_sequences for token_id in sequence if token_id == unk_id
        )
        total_tokens[split] = sum(len(sequence) for sequence in token_sequences)
        label_sequences = [
            [label_to_id[label] for label in labels]
            for _, labels in items
        ]
        sequence_lengths = [len(sequence) for sequence in token_sequences]
        input_ids = pad_sequences(token_sequences, pad_id, np.int64)
        label_ids = pad_sequences(label_sequences, 0, np.int64)
        if input_ids.shape[0]:
            positions = np.arange(input_ids.shape[1])[None, :]
            mask = positions < np.asarray(sequence_lengths)[:, None]
        else:
            mask = np.empty((0, 0), dtype=np.bool_)
        npz_data[f"{split}_input_ids"] = input_ids
        npz_data[f"{split}_label_ids"] = label_ids
        npz_data[f"{split}_mask"] = mask
        npz_data[f"{split}_lengths"] = np.asarray(sequence_lengths, dtype=np.int64)
        lengths[split] = sequence_lengths

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **npz_data)
    stats = {
        "annotation_file": display_path(annotation_path),
        "segmented_file": display_path(segmented_path),
        "split_manifest": display_path(split_path),
        "output_file": display_path(output_path),
        "documents": {split: split_documents[split] for split in split_sentences},
        "sentences": split_counts,
        "tokens": {
            split: sum(lengths[split])
            for split in split_sentences
        },
        "unk_tokens": oov_tokens,
        "unk_rate": {
            split: round(oov_tokens[split] / total_tokens[split], 6) if total_tokens[split] else 0.0
            for split in split_sentences
        },
        "lowercase_fallback": lowercase_fallback,
        "missing_segmented_annotation_sentences": len(missing_segmented),
        "split_manifest_documents_not_in_annotation": unknown_split_documents,
        "padding_id": pad_id,
        "unknown_id": unk_id,
        "embedding_shape": list(embedding.shape),
    }
    stats_path = output_path.with_suffix(".json")
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", type=Path, default=Path("data/annotation/ner_annotation_labeled.csv"))
    parser.add_argument("--segmented", type=Path, default=Path("data/processed/segmented_documents.csv"))
    parser.add_argument("--splits", type=Path, default=Path("data/splits/document_splits.csv"))
    parser.add_argument("--vocab", type=Path, default=Path("models/vocab.json"))
    parser.add_argument("--label-mapping", type=Path, default=Path("models/label_mapping.json"))
    parser.add_argument("--embedding", type=Path, default=Path("models/embedding_matrix.npy"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/ner_sequences.npz"))
    parser.add_argument("--create-splits", action="store_true")
    parser.add_argument("--train-document-count", type=int, default=128)
    parser.add_argument("--valid-document-count", type=int, default=16)
    parser.add_argument("--test-document-count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strict-segmented", action="store_true")
    parser.add_argument("--lowercase-fallback", action="store_true",
                        help="Fall back to lowercased token lookup in vocab before mapping to <UNK>.")
    args = parser.parse_args()
    try:
        prepare(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
