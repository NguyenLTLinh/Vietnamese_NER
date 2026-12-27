"""Embedding, BiLSTM, and linear emission layers for token-level BIO tagging."""

from pathlib import Path
from typing import Any, Optional, Union

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

try:
    from .crf import CRF, DEFAULT_BIO_LABELS
except ImportError:
    from crf import CRF, DEFAULT_BIO_LABELS


DEFAULT_LABEL_TO_ID = {name: index for index, name in enumerate(DEFAULT_BIO_LABELS)}

class BiLSTMTagger(nn.Module):
    """A pretrained-embedding BiLSTM that returns per-token BIO emissions."""

    def __init__(
        self,
        embedding_matrix: Any,
        hidden_size: int = 128,
        num_labels: int = 7,
        padding_idx: int = 0,
        num_layers: int = 1,
        dropout: float = 0.2,
        freeze_embeddings: bool = False,
    ) -> None:
        super().__init__()
        embeddings = torch.as_tensor(embedding_matrix, dtype=torch.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] == 0 or embeddings.shape[1] == 0:
            raise ValueError("embedding_matrix must be a non-empty [vocabulary_size, embedding_dim] matrix.")
        if not 0 <= padding_idx < embeddings.shape[0]:
            raise ValueError("padding_idx must refer to a row in embedding_matrix.")
        if hidden_size <= 0 or num_labels <= 0 or num_layers <= 0:
            raise ValueError("hidden_size, num_labels, and num_layers must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")

        self.vocab_size = int(embeddings.shape[0])
        self.embedding_dim = int(embeddings.shape[1])
        self.hidden_size = hidden_size
        self.num_labels = num_labels
        self.padding_idx = padding_idx
        self.num_layers = num_layers

        embeddings = embeddings.clone()
        embeddings[padding_idx].zero_()
        self.embedding = nn.Embedding.from_pretrained(
            embeddings, freeze=freeze_embeddings, padding_idx=padding_idx
        )
        self.bilstm = nn.LSTM(
            input_size=self.embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_labels)

    def forward(
        self,
        input_ids: Tensor,
        lengths: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Return emissions shaped [batch, sequence, num_labels].

        Padding must be on the right. Callers may pass lengths, a right-padded
        boolean mask, or neither. When neither is passed, padding_idx is used
        to infer a mask from input_ids.
        """
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch_size, sequence_length].")
        batch_size, sequence_length = input_ids.shape
        if batch_size == 0 or sequence_length == 0:
            raise ValueError("input_ids must contain a non-empty batch and sequence dimension.")

        positions = torch.arange(sequence_length, device=input_ids.device).unsqueeze(0)
        if lengths is not None:
            lengths = torch.as_tensor(lengths, device=input_ids.device, dtype=torch.long)
            if lengths.ndim != 1 or lengths.shape[0] != batch_size:
                raise ValueError("lengths must contain one value per batch item.")
            if torch.any(lengths < 0) or torch.any(lengths > sequence_length):
                raise ValueError("lengths must be between zero and sequence_length.")
            length_mask = positions < lengths.unsqueeze(1)
            if mask is not None:
                mask = torch.as_tensor(mask, device=input_ids.device, dtype=torch.bool)
                if mask.shape != input_ids.shape or not torch.equal(mask, length_mask):
                    raise ValueError("mask and lengths must describe the same right-padded tokens.")
            else:
                mask = length_mask
        elif mask is not None:
            mask = torch.as_tensor(mask, device=input_ids.device, dtype=torch.bool)
            if mask.shape != input_ids.shape:
                raise ValueError("mask must have the same [batch, sequence] shape as input_ids.")
            lengths = mask.sum(dim=1, dtype=torch.long)
            expected_mask = positions < lengths.unsqueeze(1)
            if not torch.equal(mask, expected_mask):
                raise ValueError("mask must describe right-padded sequences without internal gaps.")
        else:
            mask = input_ids.ne(self.padding_idx)
            lengths = mask.sum(dim=1, dtype=torch.long)
            expected_mask = positions < lengths.unsqueeze(1)
            if not torch.equal(mask, expected_mask):
                raise ValueError("Padding must be on the right when lengths and mask are omitted.")

        embedded = self.embedding(input_ids)
        # Packing prevents padded timesteps from entering either LSTM direction.
        # For an all-padding row, pack one safe timestep and mask all outputs to zero.
        safe_lengths = lengths.clamp(min=1)
        packed = pack_padded_sequence(
            embedded,
            safe_lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.bilstm(packed)
        contextual, _ = pad_packed_sequence(
            packed_output, batch_first=True, total_length=sequence_length
        )
        emissions = self.classifier(self.dropout(contextual))
        return emissions.masked_fill(~mask.unsqueeze(-1), 0.0)


def load_embedding_matrix(path: Union[str, Path]) -> Tensor:
    """Load a NumPy embedding matrix as a float32 tensor."""
    import numpy as np

    matrix = np.load(Path(path), allow_pickle=False)
    if matrix.ndim != 2:
        raise ValueError("Embedding matrix file must contain a 2D array.")
    return torch.from_numpy(matrix.astype(np.float32, copy=False))


class BiLSTMCRF(nn.Module):
    """End-to-end token-level NER model with CRF loss and Viterbi decoding.

    With ``tags`` supplied, ``forward`` returns the mean NLL loss. Without
    ``tags``, it returns a list of decoded label-ID sequences. Use
    ``predict_labels`` to return the corresponding BIO label strings.
    """

    def __init__(
        self,
        embedding_matrix: Any,
        label_to_id: Optional[dict] = None,
        hidden_size: int = 128,
        padding_idx: int = 0,
        num_layers: int = 1,
        dropout: float = 0.2,
        freeze_embeddings: bool = False,
        enforce_bio_constraints: bool = True,
    ) -> None:
        super().__init__()
        label_to_id = dict(label_to_id or DEFAULT_LABEL_TO_ID)
        if not label_to_id or len(set(label_to_id.values())) != len(label_to_id):
            raise ValueError("label_to_id must contain unique IDs.")
        if sorted(label_to_id.values()) != list(range(len(label_to_id))):
            raise ValueError("Label IDs must be contiguous integers starting at zero.")
        id_to_label = [None] * len(label_to_id)
        for label, label_id in label_to_id.items():
            id_to_label[label_id] = label

        self.label_to_id = label_to_id
        self.id_to_label = tuple(id_to_label)
        self.padding_idx = padding_idx
        self.encoder = BiLSTMTagger(
            embedding_matrix=embedding_matrix,
            hidden_size=hidden_size,
            num_labels=len(label_to_id),
            padding_idx=padding_idx,
            num_layers=num_layers,
            dropout=dropout,
            freeze_embeddings=freeze_embeddings,
        )
        self.crf = CRF(
            num_tags=len(label_to_id),
            label_names=self.id_to_label,
            enforce_bio_constraints=enforce_bio_constraints,
        )

    @classmethod
    def from_files(
        cls,
        embedding_matrix_path: Union[str, Path],
        vocab_path: Union[str, Path],
        label_mapping_path: Union[str, Path],
        **model_kwargs,
    ) -> "BiLSTMCRF":
        """Load matrix and mappings from the project's JSON/NumPy artifacts."""
        import json

        matrix = load_embedding_matrix(embedding_matrix_path)
        vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        label_to_id = json.loads(Path(label_mapping_path).read_text(encoding="utf-8"))
        if (not isinstance(vocab, dict) or vocab.get("<PAD>") != 0 or vocab.get("<UNK>") != 1
                or len(set(vocab.values())) != len(vocab)
                or sorted(vocab.values()) != list(range(len(vocab)))):
            raise ValueError("Vocabulary must have unique contiguous IDs with <PAD>=0 and <UNK>=1.")
        if len(vocab) != matrix.shape[0]:
            raise ValueError("Embedding matrix row count must match the vocabulary size.")
        if not isinstance(label_to_id, dict):
            raise ValueError("Label mapping must be a label-to-ID JSON object.")
        return cls(matrix, label_to_id=label_to_id, padding_idx=vocab["<PAD>"], **model_kwargs)

    def _make_mask(
        self,
        input_ids: Tensor,
        lengths: Optional[Tensor],
        mask: Optional[Tensor],
    ) -> Tensor:
        if mask is not None:
            mask = torch.as_tensor(mask, dtype=torch.bool, device=input_ids.device)
        elif lengths is not None:
            lengths = torch.as_tensor(lengths, dtype=torch.long, device=input_ids.device)
            if lengths.ndim != 1 or lengths.shape[0] != input_ids.shape[0]:
                raise ValueError("lengths must contain one value per batch item.")
            positions = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
            mask = positions < lengths.unsqueeze(1)
        else:
            mask = input_ids.ne(self.padding_idx)
        if mask.shape != input_ids.shape:
            raise ValueError("mask must have the same [batch, sequence] shape as input_ids.")
        if torch.any(mask.sum(dim=1) == 0):
            raise ValueError("Every NER sequence must contain at least one real token.")
        return mask

    def emissions(
        self,
        input_ids: Tensor,
        lengths: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        """Return BiLSTM emissions and the effective non-padding mask."""
        effective_mask = self._make_mask(input_ids, lengths, mask)
        scores = self.encoder(input_ids, lengths=lengths, mask=effective_mask)
        return scores, effective_mask

    def forward(
        self,
        input_ids: Tensor,
        tags: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
        lengths: Optional[Tensor] = None,
        reduction: str = "mean",
    ):
        """Return CRF NLL when tags are given, otherwise decoded tag IDs."""
        emission_scores, effective_mask = self.emissions(input_ids, lengths=lengths, mask=mask)
        if tags is not None:
            return self.crf(emission_scores, tags, effective_mask, reduction=reduction)
        return self.crf.decode(emission_scores, effective_mask)

    @torch.no_grad()
    def predict_labels(
        self,
        input_ids: Tensor,
        mask: Optional[Tensor] = None,
        lengths: Optional[Tensor] = None,
    ) -> list[list[str]]:
        """Run inference and map Viterbi tag IDs back to BIO label names."""
        self.eval()
        decoded_ids = self.forward(input_ids, mask=mask, lengths=lengths)
        return [[self.id_to_label[tag_id] for tag_id in path] for path in decoded_ids]
