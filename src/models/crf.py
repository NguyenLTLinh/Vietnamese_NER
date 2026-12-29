"""Linear-chain CRF for BIO sequence tagging with optional BIO constraints."""

from typing import List, Optional, Sequence

import torch
from torch import Tensor, nn


DEFAULT_BIO_LABELS = ("O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC")


class CRF(nn.Module):
    """Batch-first linear-chain CRF.

    Transition matrix rows are previous tags and columns are next tags.
    ``forward`` returns mean negative log-likelihood for training. Use
    ``decode`` to obtain the highest-scoring tag path for each sequence.
    """

    def __init__(
        self,
        num_tags: int = 7,
        label_names: Optional[Sequence[str]] = DEFAULT_BIO_LABELS,
        enforce_bio_constraints: bool = True,
    ) -> None:
        super().__init__()
        if num_tags <= 0:
            raise ValueError("num_tags must be positive.")
        if label_names is not None and len(label_names) != num_tags:
            raise ValueError("label_names must contain one name per tag ID.")
        if enforce_bio_constraints and label_names is None:
            raise ValueError("label_names are required when BIO constraints are enabled.")

        self.num_tags = num_tags
        self.label_names = tuple(label_names) if label_names is not None else None
        self.enforce_bio_constraints = enforce_bio_constraints
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
        nn.init.uniform_(self.transitions, -0.1, 0.1)

        start_allowed, transitions_allowed = self._make_bio_constraints()
        self.register_buffer("allowed_starts", start_allowed)
        self.register_buffer("allowed_transitions", transitions_allowed)

    def _make_bio_constraints(self):
        starts = torch.ones(self.num_tags, dtype=torch.bool)
        transitions = torch.ones(self.num_tags, self.num_tags, dtype=torch.bool)
        if not self.enforce_bio_constraints:
            return starts, transitions

        parsed = []
        for name in self.label_names:
            if name == "O":
                parsed.append(("O", None))
            elif name.startswith("B-") or name.startswith("I-"):
                prefix, entity_type = name.split("-", maxsplit=1)
                if not entity_type:
                    raise ValueError(f"Invalid BIO label name: {name!r}.")
                parsed.append((prefix, entity_type))
            else:
                raise ValueError(f"Unsupported label for BIO constraints: {name!r}.")

        for current_id, (prefix, _) in enumerate(parsed):
            if prefix == "I":
                starts[current_id] = False
        for previous_id, (_, previous_entity) in enumerate(parsed):
            for current_id, (prefix, current_entity) in enumerate(parsed):
                if prefix == "I" and previous_entity != current_entity:
                    transitions[previous_id, current_id] = False
        return starts, transitions

    def _validate_inputs(self, emissions: Tensor, tags: Optional[Tensor], mask: Optional[Tensor]):
        if emissions.ndim != 3 or emissions.shape[2] != self.num_tags:
            raise ValueError("emissions must have shape [batch, sequence, num_tags].")
        batch_size, sequence_length, _ = emissions.shape
        if batch_size == 0 or sequence_length == 0:
            raise ValueError("emissions must contain a non-empty batch and sequence dimension.")
        if mask is None:
            mask = torch.ones(batch_size, sequence_length, dtype=torch.bool, device=emissions.device)
        else:
            mask = torch.as_tensor(mask, dtype=torch.bool, device=emissions.device)
            if mask.shape != (batch_size, sequence_length):
                raise ValueError("mask must have shape [batch, sequence].")
        lengths = mask.long().sum(dim=1)
        if torch.any(lengths == 0):
            raise ValueError("Each sequence must contain at least one unmasked token.")
        expected_mask = torch.arange(sequence_length, device=emissions.device).unsqueeze(0) < lengths.unsqueeze(1)
        if not torch.equal(mask, expected_mask):
            raise ValueError("mask must be contiguous and right-padded, with no internal gaps.")

        if tags is not None:
            tags = torch.as_tensor(tags, dtype=torch.long, device=emissions.device)
            if tags.shape != (batch_size, sequence_length):
                raise ValueError("tags must have shape [batch, sequence].")
            active_tags = tags.masked_select(mask)
            if torch.any(active_tags < 0) or torch.any(active_tags >= self.num_tags):
                raise ValueError("Unmasked tag IDs must be in the range [0, num_tags).")
            tags = tags.masked_fill(~mask, 0)
            if self.enforce_bio_constraints:
                self._validate_bio_paths(tags, lengths)
        return mask, lengths, tags

    def _validate_bio_paths(self, tags: Tensor, lengths: Tensor) -> None:
        for batch_index, length in enumerate(lengths.detach().cpu().tolist()):
            path = tags[batch_index, :length].detach().cpu().tolist()
            if not self.allowed_starts[path[0]].item():
                raise ValueError(
                    f"BIO sequence {batch_index} starts with an I- tag, which has no matching B-/I- tag."
                )
            for previous, current in zip(path, path[1:]):
                if not self.allowed_transitions[previous, current].item():
                    previous_name = self.label_names[previous]
                    current_name = self.label_names[current]
                    raise ValueError(
                        f"Invalid BIO transition {previous_name} -> {current_name} in sequence {batch_index}."
                    )

    def _effective_scores(self):
        starts = self.start_transitions
        transitions = self.transitions
        if self.enforce_bio_constraints:
            negative_infinity = torch.tensor(float("-inf"), device=transitions.device, dtype=transitions.dtype)
            starts = starts.masked_fill(~self.allowed_starts, negative_infinity)
            transitions = transitions.masked_fill(~self.allowed_transitions, negative_infinity)
        return starts, transitions, self.end_transitions

    def _sequence_score_validated(self, emissions: Tensor, tags: Tensor, mask: Tensor, lengths: Tensor) -> Tensor:
        start_scores, transition_scores, end_scores = self._effective_scores()
        batch_indices = torch.arange(emissions.shape[0], device=emissions.device)
        score = start_scores[tags[:, 0]] + emissions[batch_indices, 0, tags[:, 0]]
        for time in range(1, emissions.shape[1]):
            step_score = transition_scores[tags[:, time - 1], tags[:, time]]
            step_score = step_score + emissions[batch_indices, time, tags[:, time]]
            score = score + torch.where(mask[:, time], step_score, torch.zeros_like(step_score))
        last_tags = tags[batch_indices, lengths - 1]
        return score + end_scores[last_tags]

    def _log_partition_validated(self, emissions: Tensor, mask: Tensor) -> Tensor:
        start_scores, transition_scores, end_scores = self._effective_scores()
        score = start_scores.unsqueeze(0) + emissions[:, 0]

        for time in range(1, emissions.shape[1]):
            candidates = score.unsqueeze(2) + transition_scores.unsqueeze(0)
            next_score = torch.logsumexp(candidates, dim=1) + emissions[:, time]
            score = torch.where(mask[:, time].unsqueeze(1), next_score, score)
        return torch.logsumexp(score + end_scores.unsqueeze(0), dim=1)

    def sequence_score(self, emissions: Tensor, tags: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """Return the score of each supplied path, shaped [batch]."""
        mask, lengths, tags = self._validate_inputs(emissions, tags, mask)
        return self._sequence_score_validated(emissions, tags, mask, lengths)

    def log_partition(self, emissions: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """Compute log-sum-exp of all valid path scores, shaped [batch]."""
        mask, _, _ = self._validate_inputs(emissions, tags=None, mask=mask)
        return self._log_partition_validated(emissions, mask)

    def log_likelihood(
        self,
        emissions: Tensor,
        tags: Tensor,
        mask: Optional[Tensor] = None,
        reduction: str = "none",
    ) -> Tensor:
        """Return sequence log-likelihood, optionally reduced over the batch."""
        mask, lengths, tags = self._validate_inputs(emissions, tags, mask)
        likelihood = (
            self._sequence_score_validated(emissions, tags, mask, lengths)
            - self._log_partition_validated(emissions, mask)
        )
        return self._reduce(likelihood, mask, reduction)

    def neg_log_likelihood(
        self,
        emissions: Tensor,
        tags: Tensor,
        mask: Optional[Tensor] = None,
        reduction: str = "mean",
    ) -> Tensor:
        """Return negative log-likelihood for use as a training loss."""
        return -self.log_likelihood(emissions, tags, mask, reduction)

    def forward(
        self,
        emissions: Tensor,
        tags: Tensor,
        mask: Optional[Tensor] = None,
        reduction: str = "mean",
    ) -> Tensor:
        """Return NLL loss. ``reduction`` may be none, sum, mean, or token_mean."""
        return self.neg_log_likelihood(emissions, tags, mask, reduction)

    @staticmethod
    def _reduce(values: Tensor, mask: Tensor, reduction: str) -> Tensor:
        if reduction == "none":
            return values
        if reduction == "sum":
            return values.sum()
        if reduction == "mean":
            return values.mean()
        if reduction == "token_mean":
            return values.sum() / mask.sum().clamp(min=1).to(values.dtype)
        raise ValueError("reduction must be one of: none, sum, mean, token_mean.")

    @torch.no_grad()
    def decode(self, emissions: Tensor, mask: Optional[Tensor] = None) -> List[List[int]]:
        """Decode one maximum-scoring valid tag sequence per batch item."""
        mask, lengths, _ = self._validate_inputs(emissions, tags=None, mask=mask)
        start_scores, transition_scores, end_scores = self._effective_scores()
        score = start_scores.unsqueeze(0) + emissions[:, 0]
        backpointers = []

        for time in range(1, emissions.shape[1]):
            candidates = score.unsqueeze(2) + transition_scores.unsqueeze(0)
            best_score, best_previous = candidates.max(dim=1)
            best_score = best_score + emissions[:, time]
            score = torch.where(mask[:, time].unsqueeze(1), best_score, score)
            backpointers.append(best_previous)

        best_scores = score + end_scores.unsqueeze(0)
        best_last_tags = best_scores.argmax(dim=1)
        paths = []
        for batch_index, length in enumerate(lengths.detach().cpu().tolist()):
            current_tag = int(best_last_tags[batch_index].item())
            path = [current_tag]
            for time in range(length - 1, 0, -1):
                current_tag = int(backpointers[time - 1][batch_index, current_tag].item())
                path.append(current_tag)
            paths.append(list(reversed(path)))
        return paths
