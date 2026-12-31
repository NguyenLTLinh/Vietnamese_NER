"""Unit tests for the inference module src/predict.py."""

import sys
import unicodedata
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import extract_entity_spans, load_predictor, predict_text


class PredictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.vocab, cls.device = load_predictor(device="cpu")

    def test_extract_entity_spans(self):
        tokens = ["Ông", "Nguyễn", "Văn", "A", "làm", "tại", "Hà", "Nội", "."]
        labels = ["O", "B-PER", "I-PER", "I-PER", "O", "O", "B-LOC", "I-LOC", "O"]
        spans = extract_entity_spans(tokens, labels)
        self.assertEqual(spans, [
            {"text": "Nguyễn Văn A", "type": "PER", "start": 1, "end": 3},
            {"text": "Hà Nội", "type": "LOC", "start": 6, "end": 7},
        ])

    def test_predict_empty_text(self):
        result = predict_text("   ", self.model, self.vocab, self.device)
        self.assertEqual(result["tokens"], [])
        self.assertEqual(result["entities"], [])

    def test_predict_handles_nfd_and_returns_valid_bio(self):
        nfc_text = "Ông Nguyễn Văn Ngọc làm việc tại Hà Nội."
        nfd_text = unicodedata.normalize("NFD", nfc_text)
        res_nfc = predict_text(nfc_text, self.model, self.vocab, self.device)
        res_nfd = predict_text(nfd_text, self.model, self.vocab, self.device)
        self.assertEqual(res_nfc["tokens"], res_nfd["tokens"])
        self.assertEqual(res_nfc["labels"], res_nfd["labels"])
        self.assertEqual(len(res_nfc["tokens"]), len(res_nfc["labels"]))
        for i, lbl in enumerate(res_nfc["labels"]):
            if lbl.startswith("I-"):
                self.assertGreater(i, 0)
                self.assertIn(res_nfc["labels"][i - 1], (f"B-{lbl[2:]}", f"I-{lbl[2:]}"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
