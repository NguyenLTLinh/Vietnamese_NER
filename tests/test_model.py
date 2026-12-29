"""Technical tests for the BiLSTM-CRF model using synthetic BIO labels."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.model import BiLSTMCRF


EMBEDDING_PATH = ROOT / "models" / "embedding_matrix.npy"
VOCAB_PATH = ROOT / "models" / "vocab.json"
LABEL_PATH = ROOT / "models" / "label_mapping.json"


class BiLSTMCRFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(17)
        cls.vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
        cls.labels = json.loads(LABEL_PATH.read_text(encoding="utf-8"))
        cls.model = BiLSTMCRF.from_files(
            EMBEDDING_PATH,
            VOCAB_PATH,
            LABEL_PATH,
            hidden_size=16,
            dropout=0.1,
        )
        cls.input_ids = torch.tensor([
            [cls.vocab["Việt"], cls.vocab["Nam"], cls.vocab["điện"], cls.vocab["<PAD>"], cls.vocab["<PAD>"]],
            [cls.vocab["Nguyễn"], cls.vocab["Văn"], cls.vocab["điện"], cls.vocab["Hà"], cls.vocab["Nội"]],
        ], dtype=torch.long)
        cls.mask = cls.input_ids.ne(cls.vocab["<PAD>"])
        cls.gold_tags = torch.tensor([
            [cls.labels["B-LOC"], cls.labels["I-LOC"], cls.labels["O"], -100, -100],
            [cls.labels["B-PER"], cls.labels["I-PER"], cls.labels["O"], cls.labels["B-LOC"], cls.labels["I-LOC"]],
        ], dtype=torch.long)

    def test_model_initializes_from_project_artifacts(self):
        self.assertEqual(self.model.encoder.embedding.num_embeddings, len(self.vocab))
        self.assertEqual(self.model.encoder.embedding.embedding_dim, 100)
        self.assertEqual(self.model.crf.num_tags, 7)
        self.assertEqual(self.model.encoder.embedding.padding_idx, self.vocab["<PAD>"])

    def test_each_layer_and_emissions_have_expected_shape(self):
        batch_size, sequence_length = self.input_ids.shape
        embedded = self.model.encoder.embedding(self.input_ids)
        contextual, _ = self.model.encoder.bilstm(embedded)
        emissions, _ = self.model.emissions(self.input_ids, mask=self.mask)
        self.assertEqual(tuple(embedded.shape), (batch_size, sequence_length, 100))
        self.assertEqual(tuple(contextual.shape), (batch_size, sequence_length, 32))
        self.assertEqual(tuple(self.model.encoder.classifier(contextual).shape), (batch_size, sequence_length, 7))
        self.assertEqual(tuple(emissions.shape), (batch_size, sequence_length, 7))

    def test_training_loss_is_finite_and_backpropagates(self):
        self.model.train()
        loss = self.model(self.input_ids, tags=self.gold_tags, mask=self.mask)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        trainable_parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        self.assertTrue(trainable_parameters)
        self.assertTrue(all(parameter.grad is not None for parameter in trainable_parameters))
        self.assertTrue(all(torch.isfinite(parameter.grad).all().item() for parameter in trainable_parameters))

    def test_padding_does_not_change_real_emissions(self):
        self.model.eval()
        with torch.no_grad():
            emissions, _ = self.model.emissions(self.input_ids, mask=self.mask)
            changed_padding = self.input_ids.clone()
            changed_padding[~self.mask] = self.vocab["điện"]
            changed_emissions, _ = self.model.emissions(changed_padding, mask=self.mask)
        self.assertTrue(torch.allclose(emissions[self.mask], changed_emissions[self.mask], atol=1e-6))
        self.assertTrue(torch.equal(emissions[~self.mask], torch.zeros_like(emissions[~self.mask])))

    def test_viterbi_returns_valid_bio_paths_and_label_names(self):
        self.model.eval()
        tag_names = list(self.model.id_to_label)
        with torch.no_grad():
            paths = self.model(self.input_ids, mask=self.mask)
            named_paths = self.model.predict_labels(self.input_ids, mask=self.mask)
        lengths = self.mask.sum(dim=1).tolist()
        self.assertEqual([len(path) for path in paths], lengths)
        self.assertEqual([len(path) for path in named_paths], lengths)
        self.assertEqual(named_paths, [[tag_names[tag_id] for tag_id in path] for path in paths])
        for path in named_paths:
            self.assertFalse(path[0].startswith("I-"))
            for previous, current in zip(path, path[1:]):
                if current.startswith("I-"):
                    self.assertIn(previous, ("B-" + current[2:], "I-" + current[2:]))

    def test_checkpoint_round_trip_preserves_inference(self):
        self.model.eval()
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "bilstm_crf.pt"
            with torch.no_grad():
                expected = self.model.emissions(self.input_ids, mask=self.mask)[0]
            torch.save(self.model.state_dict(), checkpoint_path)

            restored = BiLSTMCRF.from_files(
                EMBEDDING_PATH,
                VOCAB_PATH,
                LABEL_PATH,
                hidden_size=16,
                dropout=0.1,
            )
            restored.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
            restored.eval()
            with torch.no_grad():
                actual = restored.emissions(self.input_ids, mask=self.mask)[0]
            self.assertTrue(torch.equal(expected, actual))


if __name__ == "__main__":
    unittest.main(verbosity=2)
