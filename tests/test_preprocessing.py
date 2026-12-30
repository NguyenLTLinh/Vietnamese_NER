"""Unit tests for the consolidated preprocessing pipeline."""

import csv
import json
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing.preprocess import (
    clean_content,
    normalize_nfc,
    run_annotation,
    run_clean,
    run_corpus,
    run_segment,
    run_tokenize,
    segment_text,
    tokenize_text,
)


class PreprocessingTests(unittest.TestCase):
    def test_nfc_and_tokenization(self):
        nfd = unicodedata.normalize("NFD", "Chiều 3/12, PGS.TS. Nguyễn Văn A đến TP.HCM (186.000 đồng/lượng).")
        tokens = tokenize_text(nfd)
        self.assertEqual(tokens, [
            "Chiều", "3/12", ",", "PGS.TS", ".", "Nguyễn", "Văn", "A", "đến",
            "TP.HCM", "(", "186.000", "đồng/lượng", ")", ".",
        ])
        self.assertTrue(all(unicodedata.normalize("NFC", t) == t for t in tokens))

    def test_clean_content_removes_media_and_ui_lines(self):
        raw = "Đoạn 1 hợp lệ.\nẢnh minh họa: TTXVN\nVideo: SBS\nẢnh cắt từ clip\nXem thêm\nĐoạn 2 hợp lệ."
        cleaned, removed = clean_content(raw)
        self.assertEqual(cleaned, "Đoạn 1 hợp lệ.\nĐoạn 2 hợp lệ.")
        self.assertEqual(len(removed), 4)

    def test_segment_text_preserves_urls_and_initials(self):
        text = (
            "Xem chi tiết tại facebook.com/vinasoycorp và fptplay.vn/KQyFwB. "
            "Ông N.V.T. cho biết: \"Chúng tôi đồng ý.\""
        )
        sents = segment_text(text)
        self.assertEqual(len(sents), 2)
        self.assertIn("facebook.com/vinasoycorp", sents[0])
        self.assertIn("fptplay.vn/KQyFwB", sents[0])
        self.assertIn("N.V.T.", sents[1])

    def test_end_to_end_pipeline_and_annotation_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_csv = root / "raw.csv"
            cleaned_csv = root / "cleaned.csv"
            seg_csv = root / "segmented.csv"
            tok_csv = root / "tokenized.csv"
            ann_csv = root / "annotation.csv"
            out_dir = root / "processed"
            split_dir = root / "splits"

            with raw_csv.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["id", "content"])
                w.writeheader()
                for i in range(1, 11):
                    w.writerow({
                        "id": str(i),
                        "content": f"Bài viết số {i} tại Hà Nội.\nẢnh: Minh họa\nÔng Nguyễn Văn A làm việc tại TP.HCM.",
                    })

            clean_res = run_clean(raw_csv, cleaned_csv)
            self.assertEqual(clean_res["documents"], 10)
            self.assertEqual(clean_res["removed_lines"], 10)

            seg_res = run_segment(cleaned_csv, seg_csv)
            self.assertTrue(seg_res["passed"])
            self.assertEqual(seg_res["sentence_count"], 20)

            tok_res = run_tokenize(seg_csv, tok_csv)
            self.assertEqual(tok_res["sentences"], 20)

            ann_res = run_annotation(tok_csv, ann_csv)
            self.assertGreater(ann_res["annotation_rows"], 0)

            # Simulate labeling one row and ensure overwrite protection triggers
            with ann_csv.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            rows[0]["label"] = "O"
            with ann_csv.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["document_id", "sentence_id", "token_id", "token", "label"])
                w.writeheader()
                w.writerows(rows)
            with self.assertRaises(FileExistsError):
                run_annotation(tok_csv, ann_csv)

            corpus_res = run_corpus(cleaned_csv, seg_csv, tok_csv, out_dir, split_dir, seed=42)
            self.assertEqual(corpus_res["documents"], {"train": 8, "valid": 1, "test": 1})
            self.assertEqual(corpus_res["sentences"]["train"], 16)
            corpus_lines = (out_dir / "corpus_w2v.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(corpus_lines), 16)


if __name__ == "__main__":
    unittest.main(verbosity=2)
