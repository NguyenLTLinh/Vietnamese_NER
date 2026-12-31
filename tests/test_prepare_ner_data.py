import argparse
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.prepare_ner_data import create_fixed_splits, prepare
from src.preprocessing.prepare_w2v_corpus import read_split_manifest


class PrepareNERDataTests(unittest.TestCase):
    def test_fixed_split_supports_50_test_documents(self):
        document_ids = {str(document_id) for document_id in range(1, 195)}
        splits = create_fixed_splits(document_ids, 128, 16, 50, 42)
        counts = {
            split: sum(1 for assigned_split in splits.values() if assigned_split == split)
            for split in ("train", "valid", "test")
        }
        self.assertEqual(counts, {"train": 128, "valid": 16, "test": 50})

    def test_read_split_manifest_preserves_fixed_50_test_documents(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            manifest = Path(temporary_directory) / "document_splits.csv"
            known_ids = {str(i) for i in range(1, 195)}
            rows = []
            for i in range(1, 195):
                sp = "train" if i <= 128 else "valid" if i <= 144 else "test"
                rows.append({"document_id": str(i), "split": sp})
            with manifest.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["document_id", "split"])
                writer.writeheader()
                writer.writerows(rows)
            splits, _ = read_split_manifest(manifest, known_ids, expected_test_count=50)
            self.assertEqual({k: len(v) for k, v in splits.items()}, {"train": 128, "valid": 16, "test": 50})

    def test_prepares_padded_sequences_and_masks(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            annotation = root / "annotations.csv"
            segmented = root / "segmented.csv"
            splits = root / "splits.csv"
            vocab = root / "vocab.json"
            labels = root / "labels.json"
            embedding = root / "embedding.npy"
            output = root / "ner_sequences.npz"

            with segmented.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["document_id", "sentence_id", "sentence"])
                writer.writeheader()
                writer.writerow({"document_id": "1", "sentence_id": "1", "sentence": "A B"})

            with annotation.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["document_id", "sentence_id", "token_id", "token", "label"],
                )
                writer.writeheader()
                writer.writerows([
                    {"document_id": "1", "sentence_id": "1", "token_id": "1", "token": "A", "label": "B-PER"},
                    {"document_id": "1", "sentence_id": "1", "token_id": "2", "token": "B", "label": "O"},
                    {"document_id": "1", "sentence_id": "99", "token_id": "1", "token": "A", "label": "O"},
                ])

            with splits.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["document_id", "split"])
                writer.writeheader()
                writer.writerow({"document_id": "1", "split": "train"})

            vocab.write_text(json.dumps({"<PAD>": 0, "<UNK>": 1, "A": 2, "B": 3}), encoding="utf-8")
            labels.write_text(json.dumps({"O": 0, "B-PER": 1}), encoding="utf-8")
            np.save(embedding, np.zeros((4, 5), dtype=np.float32), allow_pickle=False)

            prepare(argparse.Namespace(
                annotation=annotation,
                segmented=segmented,
                splits=splits,
                vocab=vocab,
                label_mapping=labels,
                embedding=embedding,
                output=output,
                create_splits=False,
                seed=42,
                strict_segmented=False,
            ))

            with np.load(output) as prepared:
                np.testing.assert_array_equal(prepared["train_input_ids"], [[2, 3]])
                np.testing.assert_array_equal(prepared["train_label_ids"], [[1, 0]])
                np.testing.assert_array_equal(prepared["train_mask"], [[True, True]])
                np.testing.assert_array_equal(prepared["train_lengths"], [2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
