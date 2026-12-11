from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FeatureConfig:
    """Vocabulary sizes and sequence lengths for the teaching dataset."""

    num_users: int = 2_000
    num_items: int = 4_000
    num_categories: int = 32
    num_authors: int = 500
    num_age_buckets: int = 8
    num_genders: int = 3
    num_activity_levels: int = 5
    num_duration_buckets: int = 6
    num_hours: int = 24
    num_devices: int = 4
    num_networks: int = 4
    num_actions: int = 4
    sequence_lengths: dict[str, int] = field(
        default_factory=lambda: {
            "watch": 40,
            "like": 20,
            "skip": 20,
        }
    )


@dataclass(frozen=True)
class ModelConfig:
    """HyFormer dimensions.

    The paper's Query Boosting permutation requires ``embedding_dim`` to be
    divisible by the total token count. The demo follows the paper's 16-token
    setup: 3 sequence-specific global tokens plus 13 non-sequential tokens.
    """

    embedding_dim: int = 64
    num_heads: int = 4
    num_blocks: int = 2
    dropout: float = 0.1
    sequence_encoder: str = "transformer"
    num_non_sequence_tokens: int = 13
    prediction_hidden_dim: int = 128

    def validate(self, num_sequences: int) -> None:
        total_tokens = self.num_non_sequence_tokens + num_sequences
        if self.embedding_dim % total_tokens != 0:
            raise ValueError(
                "embedding_dim must be divisible by total token count: "
                f"{self.embedding_dim} % {total_tokens} != 0"
            )
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError(
                "embedding_dim must be divisible by num_heads: "
                f"{self.embedding_dim} % {self.num_heads} != 0"
            )
        if self.sequence_encoder not in {"transformer", "swiglu"}:
            raise ValueError(
                "sequence_encoder must be either 'transformer' or 'swiglu'"
            )
