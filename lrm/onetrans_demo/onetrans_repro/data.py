"""Synthetic short-video recommendation data.

The data are intentionally synthetic and are only for validating tensor flow,
losses, and training code. They are not substitutes for the proprietary logs
used by the papers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from torch import Tensor
from torch.utils.data import Dataset


@dataclass(frozen=True)
class VocabConfig:
    num_users: int = 128
    num_items: int = 512
    num_authors: int = 96
    num_categories: int = 24
    num_content_types: int = 4  # short video, livestream, product card, ad
    num_duration_buckets: int = 8
    num_devices: int = 4
    num_hours: int = 24
    sid_vocab_size: int = 32


def _sigmoid_sample(logit: Tensor, generator: torch.Generator) -> Tensor:
    probability = torch.sigmoid(logit)
    return (torch.rand((), generator=generator) < probability).float()


class SyntheticRankingDataset(Dataset[Dict[str, Tensor]]):
    """Pointwise examples for OneTrans and OneTrans-V2.

    Each sample contains:
      - history categorical fields: [L]
      - history dense fields: [L, 3] = watch ratio, quality, normalized age
      - candidate/user/context fields: scalar categorical values + [5] dense
      - labels: click and conversion
      - a three-level toy semantic ID for generative retrieval
    """

    def __init__(
        self,
        num_samples: int = 1024,
        history_length: int = 12,
        vocab: VocabConfig | None = None,
        seed: int = 7,
    ) -> None:
        self.vocab = vocab or VocabConfig()
        self.history_length = history_length
        self.samples = [self._make_sample(seed + index) for index in range(num_samples)]

    def _make_sample(self, seed: int) -> Dict[str, Tensor]:
        g = torch.Generator().manual_seed(seed)
        v = self.vocab

        user_id = torch.randint(v.num_users, (), generator=g)
        preferred_category = user_id.remainder(v.num_categories)
        preferred_author = (user_id * 7 + 3).remainder(v.num_authors)

        # Recent events are biased toward the user's latent preferences.
        history_category = torch.randint(v.num_categories, (self.history_length,), generator=g)
        preference_mask = torch.rand(self.history_length, generator=g) < 0.55
        history_category[preference_mask] = preferred_category
        history_author = torch.randint(v.num_authors, (self.history_length,), generator=g)
        author_mask = torch.rand(self.history_length, generator=g) < 0.35
        history_author[author_mask] = preferred_author
        history_item = torch.randint(v.num_items, (self.history_length,), generator=g)
        history_content_type = torch.multinomial(
            torch.tensor([0.72, 0.12, 0.10, 0.06]),
            self.history_length,
            replacement=True,
            generator=g,
        )
        history_duration = torch.randint(
            v.num_duration_buckets, (self.history_length,), generator=g
        )
        watch_ratio = torch.rand(self.history_length, generator=g)
        quality = torch.rand(self.history_length, generator=g)
        normalized_age = torch.linspace(1.0, 0.0, self.history_length)
        history_dense = torch.stack([watch_ratio, quality, normalized_age], dim=-1)

        candidate_item = torch.randint(v.num_items, (), generator=g)
        candidate_author = torch.randint(v.num_authors, (), generator=g)
        candidate_category = torch.randint(v.num_categories, (), generator=g)
        candidate_content_type = torch.multinomial(
            torch.tensor([0.70, 0.12, 0.12, 0.06]), 1, generator=g
        ).squeeze(0)
        candidate_duration = torch.randint(v.num_duration_buckets, (), generator=g)
        device = torch.randint(v.num_devices, (), generator=g)
        hour = torch.randint(v.num_hours, (), generator=g)

        category_match = (candidate_category == preferred_category).float()
        author_match = (candidate_author == preferred_author).float()
        history_category_match = (history_category == candidate_category).float().mean()
        history_author_match = (history_author == candidate_author).float().mean()
        candidate_quality = torch.rand((), generator=g)
        user_activity = torch.rand((), generator=g)
        recency = torch.rand((), generator=g)
        duration_norm = candidate_duration.float() / max(v.num_duration_buckets - 1, 1)
        is_short_video = (candidate_content_type == 0).float()
        candidate_dense = torch.stack(
            [candidate_quality, user_activity, recency, duration_norm, is_short_video]
        )

        click_logit = (
            -1.15
            + 1.55 * category_match
            + 0.85 * author_match
            + 1.20 * history_category_match
            + 0.55 * history_author_match
            + 0.65 * candidate_quality
            + 0.30 * user_activity
            + 0.20 * is_short_video
            + 0.15 * torch.randn((), generator=g)
        )
        click = _sigmoid_sample(click_logit, g)
        conversion_logit = (
            -2.0
            + 1.10 * category_match
            + 0.90 * candidate_quality
            + 0.35 * (candidate_content_type == 2).float()
            + 0.15 * torch.randn((), generator=g)
        )
        conversion = click * _sigmoid_sample(conversion_logit, g)

        # A toy three-level semantic ID: coarse category, item cluster, author cluster.
        sid = torch.stack(
            [
                candidate_category.remainder(v.sid_vocab_size),
                candidate_item.remainder(v.sid_vocab_size),
                candidate_author.remainder(v.sid_vocab_size),
            ]
        )

        return {
            "user_id": user_id.long(),
            "history_item": history_item.long(),
            "history_author": history_author.long(),
            "history_category": history_category.long(),
            "history_content_type": history_content_type.long(),
            "history_duration": history_duration.long(),
            "history_dense": history_dense.float(),
            "candidate_item": candidate_item.long(),
            "candidate_author": candidate_author.long(),
            "candidate_category": candidate_category.long(),
            "candidate_content_type": candidate_content_type.long(),
            "candidate_duration": candidate_duration.long(),
            "device": device.long(),
            "hour": hour.long(),
            "candidate_dense": candidate_dense.float(),
            "click": click.float(),
            "conversion": conversion.float(),
            "sid": sid.long(),
        }

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Tensor]:
        return self.samples[index]


class SyntheticSlateDataset(Dataset[Dict[str, Tensor]]):
    """Request-level candidate pools and target slates for GSR pretraining."""

    def __init__(
        self,
        num_samples: int = 512,
        history_length: int = 12,
        pool_size: int = 10,
        slate_length: int = 4,
        vocab: VocabConfig | None = None,
        seed: int = 31,
    ) -> None:
        if slate_length > pool_size:
            raise ValueError("slate_length must not exceed pool_size")
        self.vocab = vocab or VocabConfig()
        self.history_length = history_length
        self.pool_size = pool_size
        self.slate_length = slate_length
        self.samples = [self._make_sample(seed + index) for index in range(num_samples)]

    def _make_sample(self, seed: int) -> Dict[str, Tensor]:
        g = torch.Generator().manual_seed(seed)
        v = self.vocab
        user_id = torch.randint(v.num_users, (), generator=g)
        preferred_category = user_id.remainder(v.num_categories)

        history_category = torch.randint(v.num_categories, (self.history_length,), generator=g)
        history_category[torch.rand(self.history_length, generator=g) < 0.55] = preferred_category
        history = {
            "history_item": torch.randint(v.num_items, (self.history_length,), generator=g),
            "history_author": torch.randint(
                v.num_authors, (self.history_length,), generator=g
            ),
            "history_category": history_category,
            "history_content_type": torch.randint(
                v.num_content_types, (self.history_length,), generator=g
            ),
            "history_duration": torch.randint(
                v.num_duration_buckets, (self.history_length,), generator=g
            ),
            "history_dense": torch.rand(self.history_length, 3, generator=g),
        }

        candidate_item = torch.randint(v.num_items, (self.pool_size,), generator=g)
        candidate_author = torch.randint(v.num_authors, (self.pool_size,), generator=g)
        candidate_category = torch.randint(v.num_categories, (self.pool_size,), generator=g)
        candidate_content_type = torch.multinomial(
            torch.tensor([0.62, 0.14, 0.16, 0.08]),
            self.pool_size,
            replacement=True,
            generator=g,
        )
        candidate_duration = torch.randint(
            v.num_duration_buckets, (self.pool_size,), generator=g
        )
        quality = torch.rand(self.pool_size, generator=g)
        fine_rank_score = torch.rand(self.pool_size, generator=g)
        novelty = 1.0 - torch.tensor(
            [
                (history_category == category).float().mean()
                for category in candidate_category
            ]
        )
        candidate_dense = torch.stack([quality, fine_rank_score, novelty], dim=-1)

        utility = (
            1.35 * (candidate_category == preferred_category).float()
            + 0.90 * quality
            + 0.70 * fine_rank_score
            + 0.25 * novelty
            - 0.20 * (candidate_content_type == 3).float()
        )

        # Greedy teacher slate adds a diversity penalty to repeated categories.
        selected: list[int] = []
        category_count: dict[int, int] = {}
        for _ in range(self.slate_length):
            score = utility.clone()
            if selected:
                score[selected] = -torch.inf
            for index, category in enumerate(candidate_category.tolist()):
                score[index] -= 0.65 * category_count.get(category, 0)
            choice = int(score.argmax().item())
            selected.append(choice)
            category = int(candidate_category[choice].item())
            category_count[category] = category_count.get(category, 0) + 1

        return {
            "user_id": user_id.long(),
            **{key: value.long() if "dense" not in key else value.float() for key, value in history.items()},
            "candidate_item": candidate_item.long(),
            "candidate_author": candidate_author.long(),
            "candidate_category": candidate_category.long(),
            "candidate_content_type": candidate_content_type.long(),
            "candidate_duration": candidate_duration.long(),
            "candidate_dense": candidate_dense.float(),
            "target_slate": torch.tensor(selected, dtype=torch.long),
        }

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Tensor]:
        return self.samples[index]
