from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .config import FeatureConfig, ModelConfig
from .data import SEQUENCE_NAMES


def masked_mean(
    sequence: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Mean-pool ``[B, L, D]`` sequence states over valid positions."""

    weights = mask.unsqueeze(-1).to(sequence.dtype)
    return (sequence * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class SwiGLU(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate = nn.Linear(input_dim, hidden_dim)
        self.value = nn.Linear(input_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(F.silu(self.gate(x)) * self.value(x))


class NonSequenceTokenizer(nn.Module):
    """Convert 12 categorical groups plus one dense group into 13 tokens."""

    def __init__(
        self, feature_config: FeatureConfig, embedding_dim: int
    ) -> None:
        super().__init__()
        cfg = feature_config
        cardinalities = {
            "user_id": cfg.num_users,
            "age_bucket": cfg.num_age_buckets,
            "gender": cfg.num_genders,
            "activity_level": cfg.num_activity_levels,
            "item_id": cfg.num_items,
            "category_id": cfg.num_categories,
            "author_id": cfg.num_authors,
            "duration_bucket": cfg.num_duration_buckets,
            "hour": cfg.num_hours,
            "device": cfg.num_devices,
            "network": cfg.num_networks,
            "category_match": 2,
        }
        self.feature_names = tuple(cardinalities)
        self.embeddings = nn.ModuleDict(
            {
                name: nn.Embedding(size, embedding_dim)
                for name, size in cardinalities.items()
            }
        )
        self.dense_projection = nn.Sequential(
            nn.Linear(3, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.SiLU(),
        )

    def forward(
        self,
        categorical: Mapping[str, torch.Tensor],
        dense: torch.Tensor,
    ) -> torch.Tensor:
        tokens = [
            self.embeddings[name](categorical[name])
            for name in self.feature_names
        ]
        tokens.append(self.dense_projection(dense))
        return torch.stack(tokens, dim=1)


class SequenceTokenizer(nn.Module):
    """Embed item ID and side information for every behavior event."""

    def __init__(
        self,
        feature_config: FeatureConfig,
        embedding_dim: int,
        max_sequence_length: int,
        num_sequence_types: int,
    ) -> None:
        super().__init__()
        cfg = feature_config
        self.item_embedding = nn.Embedding(cfg.num_items, embedding_dim)
        self.category_embedding = nn.Embedding(
            cfg.num_categories, embedding_dim
        )
        self.author_embedding = nn.Embedding(cfg.num_authors, embedding_dim)
        self.action_embedding = nn.Embedding(cfg.num_actions, embedding_dim)
        self.position_embedding = nn.Embedding(
            max_sequence_length, embedding_dim
        )
        self.sequence_type_embedding = nn.Embedding(
            num_sequence_types, embedding_dim
        )
        self.dense_projection = nn.Linear(2, embedding_dim)
        self.output_norm = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        sequence: Mapping[str, torch.Tensor],
        sequence_type_id: int,
    ) -> torch.Tensor:
        batch_size, length = sequence["item_id"].shape
        positions = torch.arange(
            length, device=sequence["item_id"].device
        ).unsqueeze(0)
        positions = positions.expand(batch_size, -1)
        type_ids = torch.full(
            (batch_size, length),
            sequence_type_id,
            dtype=torch.long,
            device=sequence["item_id"].device,
        )
        dense_side_info = torch.stack(
            [sequence["watch_ratio"], sequence["time_gap"]], dim=-1
        )

        token = (
            self.item_embedding(sequence["item_id"])
            + self.category_embedding(sequence["category_id"])
            + self.author_embedding(sequence["author_id"])
            + self.action_embedding(sequence["action_id"])
            + self.position_embedding(positions)
            + self.sequence_type_embedding(type_ids)
            + self.dense_projection(dense_side_info)
        )
        token = self.output_norm(token)
        return token * sequence["mask"].unsqueeze(-1).to(token.dtype)


class QueryGenerator(nn.Module):
    """Generate one sequence-specific global token per behavior sequence."""

    def __init__(
        self,
        embedding_dim: int,
        num_non_sequence_tokens: int,
        num_sequences: int,
        dropout: float,
    ) -> None:
        super().__init__()
        global_info_dim = (
            num_non_sequence_tokens + num_sequences
        ) * embedding_dim
        hidden_dim = max(embedding_dim * 2, global_info_dim // 2)
        self.query_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(global_info_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, embedding_dim),
                    nn.LayerNorm(embedding_dim),
                )
                for _ in range(num_sequences)
            ]
        )

    def forward(
        self,
        non_sequence_tokens: torch.Tensor,
        sequence_states: Mapping[str, torch.Tensor],
        sequence_masks: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        pooled_sequences = [
            masked_mean(sequence_states[name], sequence_masks[name])
            for name in SEQUENCE_NAMES
        ]
        global_info = torch.cat(
            [
                non_sequence_tokens.flatten(start_dim=1),
                *pooled_sequences,
            ],
            dim=-1,
        )
        return torch.stack(
            [mlp(global_info) for mlp in self.query_mlps], dim=1
        )


class SequenceEncoderLayer(nn.Module):
    """Layer-wise sequence K/V encoder from Section 3.4.1 of the paper."""

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        dropout: float,
        encoder_type: str,
    ) -> None:
        super().__init__()
        self.encoder_type = encoder_type
        if encoder_type == "transformer":
            self.encoder = nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=num_heads,
                dim_feedforward=embedding_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
        else:
            self.encoder = SwiGLU(embedding_dim, embedding_dim * 3)
            self.norm = nn.LayerNorm(embedding_dim)
            self.dropout = nn.Dropout(dropout)

    def forward(
        self, sequence: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        if self.encoder_type == "transformer":
            output = self.encoder(
                sequence, src_key_padding_mask=~mask
            )
        else:
            output = sequence + self.dropout(self.encoder(self.norm(sequence)))
        return output * mask.unsqueeze(-1).to(output.dtype)


class QueryBoosting(nn.Module):
    """Exact subspace regrouping described by HyFormer Equations 11-15."""

    def __init__(
        self, token_count: int, embedding_dim: int, dropout: float
    ) -> None:
        super().__init__()
        if embedding_dim % token_count != 0:
            raise ValueError(
                "QueryBoosting requires embedding_dim % token_count == 0"
            )
        self.token_count = token_count
        self.embedding_dim = embedding_dim
        hidden_dim = embedding_dim * 2
        # "Per-token FFN" is implemented literally: token positions do not
        # share FFN parameters after deterministic cross-token regrouping.
        self.per_token_ffns = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(embedding_dim),
                    nn.Linear(embedding_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, embedding_dim),
                    nn.Dropout(dropout),
                )
                for _ in range(token_count)
            ]
        )
        self.output_norm = nn.LayerNorm(embedding_dim)

    def regroup_subspaces(self, tokens: torch.Tensor) -> torch.Tensor:
        batch_size, token_count, embedding_dim = tokens.shape
        if token_count != self.token_count or embedding_dim != self.embedding_dim:
            raise ValueError(
                "Unexpected token shape for QueryBoosting: "
                f"got {tuple(tokens.shape)}, expected [B, "
                f"{self.token_count}, {self.embedding_dim}]"
            )
        subspace_dim = embedding_dim // token_count
        # [B, source_token, subspace, channel]
        partitioned = tokens.reshape(
            batch_size, token_count, token_count, subspace_dim
        )
        # [B, subspace, source_token, channel] -> [B, T, D]
        return (
            partitioned.permute(0, 2, 1, 3)
            .contiguous()
            .reshape(batch_size, token_count, embedding_dim)
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        mixed = self.regroup_subspaces(tokens)
        refined = torch.stack(
            [
                ffn(mixed[:, token_index, :])
                for token_index, ffn in enumerate(self.per_token_ffns)
            ],
            dim=1,
        )
        return self.output_norm(tokens + refined)


class HyFormerBlock(nn.Module):
    """One alternating Query Decoding -> Query Boosting layer."""

    def __init__(
        self,
        model_config: ModelConfig,
        num_sequences: int,
    ) -> None:
        super().__init__()
        dim = model_config.embedding_dim
        self.num_sequences = num_sequences
        self.sequence_encoders = nn.ModuleDict(
            {
                name: SequenceEncoderLayer(
                    embedding_dim=dim,
                    num_heads=model_config.num_heads,
                    dropout=model_config.dropout,
                    encoder_type=model_config.sequence_encoder,
                )
                for name in SEQUENCE_NAMES
            }
        )
        self.cross_attentions = nn.ModuleDict(
            {
                name: nn.MultiheadAttention(
                    embed_dim=dim,
                    num_heads=model_config.num_heads,
                    dropout=model_config.dropout,
                    batch_first=True,
                )
                for name in SEQUENCE_NAMES
            }
        )
        self.query_norms = nn.ModuleDict(
            {name: nn.LayerNorm(dim) for name in SEQUENCE_NAMES}
        )
        self.query_boosting = QueryBoosting(
            token_count=(
                num_sequences + model_config.num_non_sequence_tokens
            ),
            embedding_dim=dim,
            dropout=model_config.dropout,
        )

    def forward(
        self,
        global_tokens: torch.Tensor,
        non_sequence_tokens: torch.Tensor,
        sequence_states: dict[str, torch.Tensor],
        sequence_masks: Mapping[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        decoded_queries = []
        next_sequence_states: dict[str, torch.Tensor] = {}

        for sequence_index, name in enumerate(SEQUENCE_NAMES):
            encoded_sequence = self.sequence_encoders[name](
                sequence_states[name], sequence_masks[name]
            )
            query = global_tokens[:, sequence_index : sequence_index + 1]
            cross_output, _ = self.cross_attentions[name](
                query=query,
                key=encoded_sequence,
                value=encoded_sequence,
                key_padding_mask=~sequence_masks[name],
                need_weights=False,
            )
            decoded = self.query_norms[name](query + cross_output)
            decoded_queries.append(decoded)
            next_sequence_states[name] = encoded_sequence

        decoded_global_tokens = torch.cat(decoded_queries, dim=1)
        mixed_tokens = self.query_boosting(
            torch.cat([decoded_global_tokens, non_sequence_tokens], dim=1)
        )
        # The paper's multi-sequence figure explicitly splits the Mixer output
        # back into sequence-specific globals and NS tokens for the next block.
        next_global_tokens = mixed_tokens[:, : self.num_sequences]
        next_non_sequence_tokens = mixed_tokens[:, self.num_sequences :]
        return (
            next_global_tokens,
            next_non_sequence_tokens,
            next_sequence_states,
        )


class HyFormer(nn.Module):
    """HyFormer for binary short-video engagement prediction."""

    def __init__(
        self,
        feature_config: FeatureConfig | None = None,
        model_config: ModelConfig | None = None,
    ) -> None:
        super().__init__()
        self.feature_config = feature_config or FeatureConfig()
        self.model_config = model_config or ModelConfig()
        self.num_sequences = len(SEQUENCE_NAMES)
        self.model_config.validate(self.num_sequences)

        dim = self.model_config.embedding_dim
        max_sequence_length = max(
            self.feature_config.sequence_lengths.values()
        )
        self.non_sequence_tokenizer = NonSequenceTokenizer(
            self.feature_config, dim
        )
        self.sequence_tokenizer = SequenceTokenizer(
            self.feature_config,
            dim,
            max_sequence_length=max_sequence_length,
            num_sequence_types=self.num_sequences,
        )
        self.query_generator = QueryGenerator(
            embedding_dim=dim,
            num_non_sequence_tokens=(
                self.model_config.num_non_sequence_tokens
            ),
            num_sequences=self.num_sequences,
            dropout=self.model_config.dropout,
        )
        self.blocks = nn.ModuleList(
            [
                HyFormerBlock(self.model_config, self.num_sequences)
                for _ in range(self.model_config.num_blocks)
            ]
        )
        total_tokens = (
            self.model_config.num_non_sequence_tokens + self.num_sequences
        )
        self.predictor = nn.Sequential(
            nn.LayerNorm(total_tokens * dim),
            nn.Linear(
                total_tokens * dim,
                self.model_config.prediction_hidden_dim,
            ),
            nn.SiLU(),
            nn.Dropout(self.model_config.dropout),
            nn.Linear(self.model_config.prediction_hidden_dim, 1),
        )

    def forward(self, batch: Mapping[str, object]) -> torch.Tensor:
        categorical = batch["categorical"]
        dense = batch["dense"]
        sequences = batch["sequences"]
        assert isinstance(categorical, Mapping)
        assert isinstance(dense, torch.Tensor)
        assert isinstance(sequences, Mapping)

        non_sequence_tokens = self.non_sequence_tokenizer(
            categorical, dense
        )
        sequence_states = {
            name: self.sequence_tokenizer(
                sequences[name], sequence_type_id=index
            )
            for index, name in enumerate(SEQUENCE_NAMES)
        }
        sequence_masks = {
            name: sequences[name]["mask"] for name in SEQUENCE_NAMES
        }

        global_tokens = self.query_generator(
            non_sequence_tokens, sequence_states, sequence_masks
        )
        for block in self.blocks:
            (
                global_tokens,
                non_sequence_tokens,
                sequence_states,
            ) = block(
                global_tokens,
                non_sequence_tokens,
                sequence_states,
                sequence_masks,
            )

        final_tokens = torch.cat(
            [global_tokens, non_sequence_tokens], dim=1
        )
        return self.predictor(final_tokens.flatten(start_dim=1)).squeeze(-1)
