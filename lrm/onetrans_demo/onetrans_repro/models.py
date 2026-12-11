"""Compact PyTorch implementations of the main OneTrans ideas."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .data import VocabConfig


def _causal_mask(length: int, device: torch.device) -> Tensor:
    return torch.triu(
        torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1
    )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        scale = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * scale * self.weight


class HistoryTokenizer(nn.Module):
    """Maps every behavior event to one homogeneous S token."""

    def __init__(self, vocab: VocabConfig, dim: int) -> None:
        super().__init__()
        self.item = nn.Embedding(vocab.num_items, dim)
        self.author = nn.Embedding(vocab.num_authors, dim)
        self.category = nn.Embedding(vocab.num_categories, dim)
        self.content_type = nn.Embedding(vocab.num_content_types, dim)
        self.duration = nn.Embedding(vocab.num_duration_buckets, dim)
        self.dense = nn.Linear(3, dim)
        self.norm = RMSNorm(dim)

    def forward(self, batch: Dict[str, Tensor]) -> Tensor:
        x = (
            self.item(batch["history_item"])
            + self.author(batch["history_author"])
            + self.category(batch["history_category"])
            + self.content_type(batch["history_content_type"])
            + self.duration(batch["history_duration"])
            + self.dense(batch["history_dense"])
        )
        return self.norm(x)


class CandidateFeatureEncoder(nn.Module):
    """Embeds user/item/content/context fields into one dense vector."""

    def __init__(
        self,
        vocab: VocabConfig,
        dim: int,
        dense_dim: int,
        include_context: bool = True,
    ) -> None:
        super().__init__()
        self.include_context = include_context
        self.user = nn.Embedding(vocab.num_users, dim)
        self.item = nn.Embedding(vocab.num_items, dim)
        self.author = nn.Embedding(vocab.num_authors, dim)
        self.category = nn.Embedding(vocab.num_categories, dim)
        self.content_type = nn.Embedding(vocab.num_content_types, dim)
        self.duration = nn.Embedding(vocab.num_duration_buckets, dim)
        self.device = nn.Embedding(vocab.num_devices, dim) if include_context else None
        self.hour = nn.Embedding(vocab.num_hours, dim) if include_context else None
        self.dense = nn.Linear(dense_dim, dim)
        self.norm = RMSNorm(dim)

    def forward(self, batch: Dict[str, Tensor]) -> Tensor:
        user = self.user(batch["user_id"])
        while user.ndim < batch["candidate_item"].ndim + 1:
            user = user.unsqueeze(1)
        x = (
            user
            + self.item(batch["candidate_item"])
            + self.author(batch["candidate_author"])
            + self.category(batch["candidate_category"])
            + self.content_type(batch["candidate_content_type"])
            + self.duration(batch["candidate_duration"])
            + self.dense(batch["candidate_dense"])
        )
        if self.include_context:
            x = x + self.device(batch["device"]) + self.hour(batch["hour"])
        return self.norm(x)


class AutoSplitTokenizer(nn.Module):
    """Projects all NS features once, then reshapes them into fixed token slots."""

    def __init__(self, input_dim: int, dim: int, num_tokens: int) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.dim = dim
        self.proj = nn.Sequential(
            nn.Linear(input_dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim * num_tokens),
        )

    def forward(self, feature: Tensor) -> Tensor:
        return self.proj(feature).view(feature.shape[0], self.num_tokens, self.dim)


class MixedLinear(nn.Module):
    """Shared weights for S tokens and one parameter set per NS token slot."""

    def __init__(self, in_dim: int, out_dim: int, num_ns_tokens: int) -> None:
        super().__init__()
        self.num_ns_tokens = num_ns_tokens
        self.shared = nn.Linear(in_dim, out_dim)
        self.ns_weight = nn.Parameter(
            torch.empty(num_ns_tokens, out_dim, in_dim)
        )
        self.ns_bias = nn.Parameter(torch.zeros(num_ns_tokens, out_dim))
        nn.init.xavier_uniform_(self.ns_weight)

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[1] < self.num_ns_tokens:
            raise ValueError("token sequence is shorter than the NS suffix")
        seq_length = x.shape[1] - self.num_ns_tokens
        seq_out = self.shared(x[:, :seq_length])
        ns_x = x[:, seq_length:]
        ns_out = torch.einsum("bni,noi->bno", ns_x, self.ns_weight)
        ns_out = ns_out + self.ns_bias.unsqueeze(0)
        return torch.cat([seq_out, ns_out], dim=1)


class MixedCausalAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, num_ns_tokens: int) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = MixedLinear(dim, dim * 3, num_ns_tokens)
        self.out = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        batch_size, token_count, _ = x.shape
        qkv = self.qkv(x).view(
            batch_size, token_count, 3, self.num_heads, self.head_dim
        )
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        score = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        score = score.masked_fill(
            _causal_mask(token_count, x.device).view(1, 1, token_count, token_count),
            torch.finfo(score.dtype).min,
        )
        probability = score.softmax(dim=-1)
        output = torch.matmul(probability, v).transpose(1, 2).contiguous()
        return self.out(output.view(batch_size, token_count, self.dim))


class MixedFFN(nn.Module):
    def __init__(self, dim: int, expansion: int, num_ns_tokens: int) -> None:
        super().__init__()
        hidden_dim = dim * expansion
        self.up = MixedLinear(dim, hidden_dim, num_ns_tokens)
        self.down = MixedLinear(hidden_dim, dim, num_ns_tokens)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.up(x)))


class OneTransBlock(nn.Module):
    """Pre-norm causal block with mixed S/NS parameterization."""

    def __init__(
        self, dim: int, num_heads: int, num_ns_tokens: int, expansion: int = 3
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(dim)
        self.attn = MixedCausalAttention(dim, num_heads, num_ns_tokens)
        self.ffn_norm = RMSNorm(dim)
        self.ffn = MixedFFN(dim, expansion, num_ns_tokens)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.attn_norm(x))
        return x + self.ffn(self.ffn_norm(x))


class PyramidOneTransEncoder(nn.Module):
    """Drops old S queries after each block while always retaining the NS suffix."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_layers: int,
        num_ns_tokens: int,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.num_ns_tokens = num_ns_tokens
        self.blocks = nn.ModuleList(
            [
                OneTransBlock(dim, num_heads, num_ns_tokens)
                for _ in range(num_layers)
            ]
        )

    def _schedule(self, seq_length: int) -> list[int]:
        final_length = min(seq_length, self.num_ns_tokens)
        points = torch.linspace(
            float(seq_length), float(final_length), self.num_layers + 1
        )[1:]
        return [max(final_length, int(round(value.item()))) for value in points]

    def forward(self, seq_tokens: Tensor, ns_tokens: Tensor) -> Tensor:
        x = torch.cat([seq_tokens, ns_tokens], dim=1)
        current_seq_length = seq_tokens.shape[1]
        for block, next_seq_length in zip(
            self.blocks, self._schedule(current_seq_length)
        ):
            x = block(x)
            seq_part = x[:, :current_seq_length]
            ns_part = x[:, current_seq_length:]
            seq_part = seq_part[:, -next_seq_length:]
            x = torch.cat([seq_part, ns_part], dim=1)
            current_seq_length = next_seq_length
        return x[:, -self.num_ns_tokens :]


class OneTransRanker(nn.Module):
    """OneTrans ranking reproduction with CTR and CVR heads."""

    def __init__(
        self,
        vocab: VocabConfig | None = None,
        dim: int = 48,
        num_heads: int = 4,
        num_layers: int = 3,
        num_ns_tokens: int = 4,
    ) -> None:
        super().__init__()
        self.vocab = vocab or VocabConfig()
        self.history_tokenizer = HistoryTokenizer(self.vocab, dim)
        self.feature_encoder = CandidateFeatureEncoder(self.vocab, dim, dense_dim=5)
        self.ns_tokenizer = AutoSplitTokenizer(dim, dim, num_ns_tokens)
        self.encoder = PyramidOneTransEncoder(
            dim, num_heads, num_layers, num_ns_tokens
        )
        self.head = nn.Sequential(
            nn.Linear(dim * num_ns_tokens, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, 2),
        )

    def forward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        seq_tokens = self.history_tokenizer(batch)
        candidate_feature = self.feature_encoder(batch)
        ns_tokens = self.ns_tokenizer(candidate_feature)
        ns_states = self.encoder(seq_tokens, ns_tokens)
        logits = self.head(ns_states.flatten(1))
        return {"click_logit": logits[:, 0], "conversion_logit": logits[:, 1]}

    @staticmethod
    def loss(outputs: Dict[str, Tensor], batch: Dict[str, Tensor]) -> Tensor:
        click_loss = F.binary_cross_entropy_with_logits(
            outputs["click_logit"], batch["click"]
        )
        conversion_loss = F.binary_cross_entropy_with_logits(
            outputs["conversion_logit"], batch["conversion"]
        )
        return click_loss + conversion_loss


class SharedHistoryBackbone(nn.Module):
    """Candidate-independent causal history encoder used once by V2."""

    def __init__(self, vocab: VocabConfig, dim: int, num_heads: int, num_layers: int):
        super().__init__()
        self.tokenizer = HistoryTokenizer(vocab, dim)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * 3,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = RMSNorm(dim)

    def forward(self, batch: Dict[str, Tensor]) -> Tensor:
        x = self.tokenizer(batch)
        mask = _causal_mask(x.shape[1], x.device)
        return self.norm(self.encoder(x, mask=mask))


class StageReader(nn.Module):
    """Stage-specific tokens read the same cached user context."""

    def __init__(self, dim: int, num_heads: int, num_tokens: int) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.seed = nn.Parameter(torch.randn(num_tokens, dim) * 0.02)
        self.feature = nn.Linear(dim, dim * num_tokens)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ffn = nn.Sequential(
            RMSNorm(dim), nn.Linear(dim, dim * 3), nn.SiLU(), nn.Linear(dim * 3, dim)
        )

    def forward(self, history: Tensor, feature: Tensor) -> Tensor:
        batch_size = history.shape[0]
        token = self.seed.unsqueeze(0).expand(batch_size, -1, -1)
        token = token + self.feature(feature).view(batch_size, self.num_tokens, -1)
        readout, _ = self.cross_attn(token, history, history, need_weights=False)
        token = token + readout
        return token + self.ffn(token)


class OneTransV2Mini(nn.Module):
    """Teaching-sized V2: shared history, three tasks, and in-model KD.

    The production paper uses one mixed-parameter Transformer and a stage
    visibility mask. This compact version computes the candidate-independent
    causal history once and lets lightweight stage readers consume it.
    """

    def __init__(
        self,
        vocab: VocabConfig | None = None,
        dim: int = 48,
        num_heads: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.vocab = vocab or VocabConfig()
        self.history = SharedHistoryBackbone(
            self.vocab, dim, num_heads, num_layers
        )
        self.candidate = CandidateFeatureEncoder(self.vocab, dim, dense_dim=5)
        self.retrieval_reader = StageReader(dim, num_heads, num_tokens=2)
        self.prerank_reader = StageReader(dim, num_heads, num_tokens=1)
        self.finerank_reader = StageReader(dim, num_heads, num_tokens=4)
        self.sid_heads = nn.ModuleList(
            [nn.Linear(dim, self.vocab.sid_vocab_size) for _ in range(3)]
        )
        self.prerank_head = nn.Linear(dim, 2)
        self.finerank_head = nn.Linear(dim * 4, 2)

    def forward(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        shared_history = self.history(batch)
        feature = self.candidate(batch)
        retrieval = self.retrieval_reader(shared_history, feature).mean(dim=1)
        prerank = self.prerank_reader(shared_history, feature).squeeze(1)
        finerank = self.finerank_reader(shared_history, feature).flatten(1)
        return {
            "sid_logits": torch.stack([head(retrieval) for head in self.sid_heads], dim=1),
            "prerank_logits": self.prerank_head(prerank),
            "finerank_logits": self.finerank_head(finerank),
        }

    @staticmethod
    def loss(
        outputs: Dict[str, Tensor],
        batch: Dict[str, Tensor],
        retrieval_weight: float = 0.1,
        kd_weight: float = 1.0,
        temperature: float = 0.5,
    ) -> tuple[Tensor, Dict[str, Tensor]]:
        sid_loss = sum(
            F.cross_entropy(outputs["sid_logits"][:, level], batch["sid"][:, level])
            for level in range(3)
        )
        labels = torch.stack([batch["click"], batch["conversion"]], dim=-1)
        prerank_loss = F.binary_cross_entropy_with_logits(
            outputs["prerank_logits"], labels
        )
        finerank_loss = F.binary_cross_entropy_with_logits(
            outputs["finerank_logits"], labels
        )

        # Equation (8) in V2: center teacher/student logits and detach teacher.
        teacher = outputs["finerank_logits"].detach()
        student = outputs["prerank_logits"]
        teacher_centered = (teacher - teacher.mean(dim=0, keepdim=True)) / temperature
        student_centered = (student - student.mean(dim=0, keepdim=True)) / temperature
        kd_target = torch.sigmoid(teacher_centered)
        kd_loss = F.binary_cross_entropy_with_logits(student_centered, kd_target)
        total = (
            retrieval_weight * sid_loss
            + prerank_loss
            + finerank_loss
            + kd_weight * kd_loss
        )
        return total, {
            "retrieval": sid_loss.detach(),
            "prerank": prerank_loss.detach(),
            "finerank": finerank_loss.detach(),
            "kd": kd_loss.detach(),
        }


@dataclass
class SlateConstraints:
    max_per_category: int = 2
    max_ads: int = 1
    similarity_penalty: float = 0.2


class OneTransGSRMini(nn.Module):
    """Autoregressive pointer decoder over a request-specific candidate pool."""

    def __init__(
        self,
        vocab: VocabConfig | None = None,
        dim: int = 48,
        num_heads: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.vocab = vocab or VocabConfig()
        self.history_tokenizer = HistoryTokenizer(self.vocab, dim)
        self.candidate_tokenizer = CandidateFeatureEncoder(
            self.vocab, dim, dense_dim=3, include_context=False
        )
        encoder_layer = nn.TransformerEncoderLayer(
            dim,
            num_heads,
            dim_feedforward=dim * 3,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.prefill = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        decoder_layer = nn.TransformerDecoderLayer(
            dim,
            num_heads,
            dim_feedforward=dim * 3,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.bos = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def _memory(self, batch: Dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        history = self.history_tokenizer(batch)
        candidate = self.candidate_tokenizer(batch)
        memory = self.prefill(torch.cat([history, candidate], dim=1))
        candidate_state = memory[:, history.shape[1] :]
        return memory, candidate_state

    def _step_logits(
        self,
        generated: Tensor,
        memory: Tensor,
        candidate_state: Tensor,
    ) -> Tensor:
        causal = _causal_mask(generated.shape[1], generated.device)
        decoded = self.decoder(generated, memory, tgt_mask=causal)
        query = F.normalize(decoded[:, -1], dim=-1)
        # Stop-gradient follows OneTrans-GSR Eq. (8) and avoids output-path collapse.
        candidate_key = F.normalize(candidate_state.detach(), dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return scale * torch.einsum("bd,bnd->bn", query, candidate_key)

    def forward(
        self, batch: Dict[str, Tensor], target_slate: Tensor
    ) -> Tensor:
        """Teacher-forced logits with shape [B, T, candidate_pool]."""
        memory, candidate_state = self._memory(batch)
        generated = self.bos.expand(memory.shape[0], -1, -1)
        selected_mask = torch.zeros(
            candidate_state.shape[:2], dtype=torch.bool, device=memory.device
        )
        all_logits = []
        for step in range(target_slate.shape[1]):
            logits = self._step_logits(generated, memory, candidate_state)
            # Autograd saves the mask for backward. Use a per-step snapshot because
            # selected_mask is updated in-place for the next decoding position.
            logits = logits.masked_fill(
                selected_mask.clone(), torch.finfo(logits.dtype).min
            )
            all_logits.append(logits)
            target = target_slate[:, step]
            selected_mask.scatter_(1, target.unsqueeze(1), True)
            chosen = candidate_state.gather(
                1, target[:, None, None].expand(-1, 1, candidate_state.shape[-1])
            )
            generated = torch.cat([generated, chosen], dim=1)
        return torch.stack(all_logits, dim=1)

    @staticmethod
    def loss(logits: Tensor, target_slate: Tensor) -> Tensor:
        return F.cross_entropy(
            logits.flatten(0, 1), target_slate.flatten(0, 1)
        )

    @torch.no_grad()
    def generate(
        self,
        batch: Dict[str, Tensor],
        slate_length: int,
        constraints: SlateConstraints | None = None,
    ) -> Tensor:
        constraints = constraints or SlateConstraints()
        memory, candidate_state = self._memory(batch)
        generated = self.bos.expand(memory.shape[0], -1, -1)
        pool_size = candidate_state.shape[1]
        selected_mask = torch.zeros(
            memory.shape[0], pool_size, dtype=torch.bool, device=memory.device
        )
        result = []
        for _ in range(slate_length):
            logits = self._step_logits(generated, memory, candidate_state)
            logits = logits.masked_fill(selected_mask, torch.finfo(logits.dtype).min)
            for row in range(memory.shape[0]):
                selected = result and torch.stack(result, dim=1)[row].tolist() or []
                category = batch["candidate_category"][row]
                content_type = batch["candidate_content_type"][row]
                for index in range(pool_size):
                    cat_count = sum(
                        int(category[old].item() == category[index].item())
                        for old in selected
                    )
                    ad_count = sum(
                        int(content_type[old].item() == 3) for old in selected
                    )
                    if cat_count >= constraints.max_per_category:
                        logits[row, index] = torch.finfo(logits.dtype).min
                    if content_type[index].item() == 3 and ad_count >= constraints.max_ads:
                        logits[row, index] = torch.finfo(logits.dtype).min
                    if selected:
                        similarity = F.cosine_similarity(
                            candidate_state[row, index].unsqueeze(0),
                            candidate_state[row, selected],
                            dim=-1,
                        ).mean()
                        logits[row, index] -= constraints.similarity_penalty * similarity
            choice = logits.argmax(dim=-1)
            result.append(choice)
            selected_mask.scatter_(1, choice.unsqueeze(1), True)
            chosen = candidate_state.gather(
                1, choice[:, None, None].expand(-1, 1, candidate_state.shape[-1])
            )
            generated = torch.cat([generated, chosen], dim=1)
        return torch.stack(result, dim=1)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
