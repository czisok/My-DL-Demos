from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import FeatureConfig


SEQUENCE_NAMES = ("watch", "like", "skip")


@dataclass
class _World:
    """Latent synthetic world used to create learnable, non-random labels."""

    user_preference: np.ndarray
    item_category: np.ndarray
    item_author: np.ndarray
    item_quality: np.ndarray
    author_quality: np.ndarray


class SyntheticShortVideoDataset(Dataset[dict[str, Any]]):
    """Synthetic short-video exposure logs for architecture verification.

    This dataset is intentionally synthetic. It is not a reproduction of the
    private industrial dataset in the paper. Labels are generated from hidden
    user-category affinity, candidate quality, context, and historical actions,
    so a correctly wired model can learn a real signal instead of memorizing
    independent random labels.
    """

    def __init__(
        self,
        num_samples: int,
        feature_config: FeatureConfig | None = None,
        seed: int = 2026,
    ) -> None:
        self.num_samples = num_samples
        self.config = feature_config or FeatureConfig()
        self.seed = seed
        self._world = self._build_world()

    def _build_world(self) -> _World:
        rng = np.random.default_rng(self.seed)
        cfg = self.config
        user_preference = rng.normal(
            0.0, 1.0, size=(cfg.num_users, cfg.num_categories)
        ).astype(np.float32)
        # Give every user a few visibly stronger interests.
        for user_id in range(cfg.num_users):
            favorite_categories = rng.choice(
                cfg.num_categories, size=3, replace=False
            )
            user_preference[user_id, favorite_categories] += 2.5

        return _World(
            user_preference=user_preference,
            item_category=rng.integers(
                0, cfg.num_categories, size=cfg.num_items, dtype=np.int64
            ),
            item_author=rng.integers(
                0, cfg.num_authors, size=cfg.num_items, dtype=np.int64
            ),
            item_quality=rng.normal(0.0, 0.8, size=cfg.num_items).astype(
                np.float32
            ),
            author_quality=rng.normal(0.0, 0.5, size=cfg.num_authors).astype(
                np.float32
            ),
        )

    def __len__(self) -> int:
        return self.num_samples

    def _sample_sequence(
        self,
        rng: np.random.Generator,
        user_id: int,
        sequence_name: str,
        max_length: int,
    ) -> dict[str, np.ndarray]:
        cfg = self.config
        world = self._world
        min_length = max(4, max_length // 3)
        length = int(rng.integers(min_length, max_length + 1))

        preference = world.user_preference[user_id]
        if sequence_name == "like":
            category_logits = preference * 1.5
            action_id = 2
            watch_center = 0.92
        elif sequence_name == "skip":
            category_logits = -preference
            action_id = 3
            watch_center = 0.12
        else:
            category_logits = preference
            action_id = 1
            watch_center = 0.68

        probabilities = np.exp(category_logits - category_logits.max())
        probabilities /= probabilities.sum()
        categories = rng.choice(
            cfg.num_categories, size=length, p=probabilities
        ).astype(np.int64)

        # Sampling an item with the selected category makes the history
        # semantically consistent while retaining item-level noise.
        item_ids = np.empty(length, dtype=np.int64)
        for index, category in enumerate(categories):
            candidates = np.flatnonzero(world.item_category == category)
            item_ids[index] = int(rng.choice(candidates))

        authors = world.item_author[item_ids]
        actions = np.full(length, action_id, dtype=np.int64)
        watch_ratio = np.clip(
            rng.normal(watch_center, 0.16, size=length), 0.0, 1.0
        ).astype(np.float32)
        # Log-scaled recency: smaller values are more recent.
        time_gap = np.sort(
            rng.uniform(0.0, 1.0, size=length).astype(np.float32)
        )[::-1]

        padding = max_length - length
        mask = np.concatenate(
            [
                np.ones(length, dtype=np.bool_),
                np.zeros(padding, dtype=np.bool_),
            ]
        )

        def pad(values: np.ndarray, value: int | float = 0) -> np.ndarray:
            return np.pad(values, (0, padding), constant_values=value)

        return {
            "item_id": pad(item_ids),
            "category_id": pad(categories),
            "author_id": pad(authors),
            "action_id": pad(actions),
            "watch_ratio": pad(watch_ratio),
            "time_gap": pad(time_gap, value=1.0),
            "mask": mask,
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        cfg = self.config
        world = self._world
        # Per-index RNG makes samples deterministic regardless of DataLoader order.
        rng = np.random.default_rng(self.seed * 1_000_003 + index)

        user_id = int(rng.integers(cfg.num_users))
        item_id = int(rng.integers(cfg.num_items))
        category_id = int(world.item_category[item_id])
        author_id = int(world.item_author[item_id])
        age_bucket = int(rng.integers(cfg.num_age_buckets))
        gender = int(rng.integers(cfg.num_genders))
        activity_level = int(rng.integers(cfg.num_activity_levels))
        duration_bucket = int(rng.integers(cfg.num_duration_buckets))
        hour = int(rng.integers(cfg.num_hours))
        device = int(rng.integers(cfg.num_devices))
        network = int(rng.integers(cfg.num_networks))

        sequences = {
            name: self._sample_sequence(
                rng, user_id, name, cfg.sequence_lengths[name]
            )
            for name in SEQUENCE_NAMES
        }

        favorite_category = int(world.user_preference[user_id].argmax())
        category_match = int(category_id == favorite_category)
        user_watch_ratio = float(
            sequences["watch"]["watch_ratio"][
                sequences["watch"]["mask"]
            ].mean()
        )
        candidate_quality = float(
            world.item_quality[item_id] + world.author_quality[author_id]
        )
        candidate_age_hours = float(rng.exponential(scale=24.0))

        # The hidden engagement function intentionally combines user, item,
        # context, cross features, and all three histories.
        like_categories = sequences["like"]["category_id"][
            sequences["like"]["mask"]
        ]
        skip_categories = sequences["skip"]["category_id"][
            sequences["skip"]["mask"]
        ]
        like_match = float(np.mean(like_categories == category_id))
        skip_match = float(np.mean(skip_categories == category_id))
        evening_bonus = 0.35 if hour >= 19 or hour <= 1 else 0.0
        weak_network_penalty = -0.30 if network == 0 and duration_bucket >= 4 else 0.0

        logit = (
            0.75 * world.user_preference[user_id, category_id]
            + 0.90 * candidate_quality
            + 1.30 * like_match
            - 1.50 * skip_match
            + 0.65 * category_match
            + 0.45 * user_watch_ratio
            - 0.012 * candidate_age_hours
            + evening_bonus
            + weak_network_penalty
            - 1.15
            + float(rng.normal(0.0, 0.35))
        )
        probability = 1.0 / (1.0 + np.exp(-logit))
        label = float(rng.random() < probability)

        return {
            "categorical": {
                "user_id": user_id,
                "age_bucket": age_bucket,
                "gender": gender,
                "activity_level": activity_level,
                "item_id": item_id,
                "category_id": category_id,
                "author_id": author_id,
                "duration_bucket": duration_bucket,
                "hour": hour,
                "device": device,
                "network": network,
                "category_match": category_match,
            },
            "dense": np.asarray(
                [
                    user_watch_ratio,
                    np.tanh(candidate_quality),
                    np.log1p(candidate_age_hours) / np.log(24.0 * 30.0),
                ],
                dtype=np.float32,
            ),
            "sequences": sequences,
            "label": label,
        }


def collate_short_video_batch(
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """Stack nested sample dictionaries into batch-first tensors."""

    categorical_names = samples[0]["categorical"].keys()
    categorical = {
        name: torch.tensor(
            [sample["categorical"][name] for sample in samples],
            dtype=torch.long,
        )
        for name in categorical_names
    }
    dense = torch.from_numpy(
        np.stack([sample["dense"] for sample in samples])
    )

    sequences: dict[str, dict[str, torch.Tensor]] = {}
    for sequence_name in SEQUENCE_NAMES:
        sequence_batch: dict[str, torch.Tensor] = {}
        for feature_name in samples[0]["sequences"][sequence_name]:
            values = np.stack(
                [
                    sample["sequences"][sequence_name][feature_name]
                    for sample in samples
                ]
            )
            if feature_name == "mask":
                sequence_batch[feature_name] = torch.from_numpy(values).bool()
            elif feature_name in {"watch_ratio", "time_gap"}:
                sequence_batch[feature_name] = torch.from_numpy(values).float()
            else:
                sequence_batch[feature_name] = torch.from_numpy(values).long()
        sequences[sequence_name] = sequence_batch

    labels = torch.tensor(
        [sample["label"] for sample in samples], dtype=torch.float32
    )
    return {
        "categorical": categorical,
        "dense": dense,
        "sequences": sequences,
        "label": labels,
    }
