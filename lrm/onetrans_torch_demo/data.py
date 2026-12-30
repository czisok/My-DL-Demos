from __future__ import annotations

from typing import Dict

import torch
from torch.utils.data import Dataset

from .config import ModelConfig


TensorDict = Dict[str, torch.Tensor]


class MockShortVideoDataset(Dataset):
    """按样本即时生成可学习的短视频推荐 mock 数据。

    这里没有使用纯随机标签。点击、点赞、关注和观看时长都与用户活跃度、
    用户偏好类目、作者质量、内容时长及历史行为有关，因此小模型能够在若干
    epoch 内学到非随机信号，便于验证多任务训练和评估指标是否完整工作。
    """

    def __init__(self, num_samples: int, config: ModelConfig, seed: int = 2026):
        self.num_samples = num_samples
        self.config = config
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    @staticmethod
    def _categorical_sequence(
        generator: torch.Generator,
        max_len: int,
        valid_len: int,
        high: int,
    ) -> torch.Tensor:
        """生成以 0 为 padding 的定长离散序列，输出 shape 为 [L]。"""
        values = torch.zeros(max_len, dtype=torch.long)
        values[:valid_len] = torch.randint(
            low=1, high=high, size=(valid_len,), generator=generator
        )
        return values

    def __getitem__(self, index: int) -> TensorDict:
        cfg = self.config
        generator = torch.Generator().manual_seed(self.seed + index)

        # ------------------------- 普通用户特征 -------------------------
        user_id = torch.randint(1, cfg.num_users, (), generator=generator)
        age_bucket = torch.randint(1, cfg.num_age_buckets, (), generator=generator)
        gender = torch.randint(1, 3, (), generator=generator)
        activity_level = torch.randint(
            1, cfg.num_activity_levels, (), generator=generator
        )
        device = torch.randint(1, cfg.num_devices, (), generator=generator)

        # ---------------------- item 与 author 特征 ---------------------
        item_id = torch.randint(1, cfg.num_items, (), generator=generator)
        item_category = torch.randint(
            1, cfg.num_categories, (), generator=generator
        )
        item_tag = torch.randint(1, cfg.num_tags, (), generator=generator)
        item_duration = torch.randint(
            5, cfg.max_watch_seconds + 1, (), generator=generator
        ).float()
        author_id = torch.randint(1, cfg.num_authors, (), generator=generator)
        author_level = torch.randint(
            1, cfg.num_author_levels, (), generator=generator
        )

        # --------------------------- context ---------------------------
        hour = torch.randint(0, 24, (), generator=generator)
        scene = torch.randint(1, cfg.num_scenes, (), generator=generator)
        network = torch.randint(1, cfg.num_networks, (), generator=generator)

        # ----------------------- 普通序列 1：看播 -----------------------
        watch_len = int(
            torch.randint(
                max(5, cfg.watch_seq_len // 3),
                cfg.watch_seq_len + 1,
                (),
                generator=generator,
            )
        )
        watch_item_ids = self._categorical_sequence(
            generator, cfg.watch_seq_len, watch_len, cfg.num_items
        )
        watch_categories = self._categorical_sequence(
            generator, cfg.watch_seq_len, watch_len, cfg.num_categories
        )
        watch_durations = self._categorical_sequence(
            generator, cfg.watch_seq_len, watch_len, cfg.num_duration_buckets
        )
        watch_mask = torch.arange(cfg.watch_seq_len) < watch_len

        # ----------------------- 普通序列 2：互动 -----------------------
        interact_len = int(
            torch.randint(
                max(3, cfg.interact_seq_len // 3),
                cfg.interact_seq_len + 1,
                (),
                generator=generator,
            )
        )
        interact_item_ids = self._categorical_sequence(
            generator, cfg.interact_seq_len, interact_len, cfg.num_items
        )
        interact_author_ids = self._categorical_sequence(
            generator, cfg.interact_seq_len, interact_len, cfg.num_authors
        )
        interact_actions = self._categorical_sequence(
            generator, cfg.interact_seq_len, interact_len, cfg.num_action_types
        )
        interact_mask = torch.arange(cfg.interact_seq_len) < interact_len

        # ----------------------- 1K 长行为序列 --------------------------
        # 有效长度在 300~1000 间变化。padding 位置全部为 0，后续通过 mask
        # 阻止这些位置参与 OneTrans 的 Cross Attention。
        long_len = int(
            torch.randint(
                min(300, cfg.long_seq_len),
                cfg.long_seq_len + 1,
                (),
                generator=generator,
            )
        )
        long_item_ids = self._categorical_sequence(
            generator, cfg.long_seq_len, long_len, cfg.num_items
        )
        long_author_ids = self._categorical_sequence(
            generator, cfg.long_seq_len, long_len, cfg.num_authors
        )
        long_categories = self._categorical_sequence(
            generator, cfg.long_seq_len, long_len, cfg.num_categories
        )
        long_actions = self._categorical_sequence(
            generator, cfg.long_seq_len, long_len, cfg.num_action_types
        )
        long_watch_buckets = self._categorical_sequence(
            generator, cfg.long_seq_len, long_len, cfg.num_duration_buckets
        )
        long_mask = torch.arange(cfg.long_seq_len) < long_len

        # -------------------------- 可学习标签 --------------------------
        preferred_category = (user_id % (cfg.num_categories - 1)) + 1
        category_match = (preferred_category == item_category).float()
        history_match = (
            (watch_categories[:watch_len] == item_category).float().mean()
        )
        activity = activity_level.float() / max(cfg.num_activity_levels - 1, 1)
        author_quality = author_level.float() / max(cfg.num_author_levels - 1, 1)
        evening = ((hour >= 18) & (hour <= 23)).float()
        noise = torch.randn((), generator=generator) * 0.25

        click_logit = (
            -1.4
            + 1.6 * category_match
            + 1.2 * history_match
            + 0.8 * activity
            + 0.4 * author_quality
            + 0.25 * evening
            + noise
        )
        like_logit = (
            -2.0
            + 1.5 * category_match
            + 1.0 * history_match
            + 0.8 * author_quality
            + noise
        )
        follow_logit = (
            -2.5
            + 1.4 * author_quality
            + 0.7 * history_match
            + 0.4 * activity
            + noise
        )

        click = (torch.rand((), generator=generator) < click_logit.sigmoid()).float()
        like = (torch.rand((), generator=generator) < like_logit.sigmoid()).float()
        follow = (
            torch.rand((), generator=generator) < follow_logit.sigmoid()
        ).float()

        duration_preference = (
            0.20
            + 0.35 * category_match
            + 0.25 * history_match
            + 0.15 * activity
            + 0.10 * author_quality
        )
        watch_seconds = (
            item_duration * duration_preference
            + click * 50.0
            + like * 30.0
            + torch.randn((), generator=generator) * 18.0
        ).clamp(0.0, float(cfg.max_watch_seconds))

        return {
            "user_id": user_id,
            "age_bucket": age_bucket,
            "gender": gender,
            "activity_level": activity_level,
            "device": device,
            "item_id": item_id,
            "item_category": item_category,
            "item_tag": item_tag,
            "item_duration": item_duration,
            "author_id": author_id,
            "author_level": author_level,
            "hour": hour,
            "scene": scene,
            "network": network,
            "watch_item_ids": watch_item_ids,
            "watch_categories": watch_categories,
            "watch_durations": watch_durations,
            "watch_mask": watch_mask,
            "interact_item_ids": interact_item_ids,
            "interact_author_ids": interact_author_ids,
            "interact_actions": interact_actions,
            "interact_mask": interact_mask,
            "long_item_ids": long_item_ids,
            "long_author_ids": long_author_ids,
            "long_categories": long_categories,
            "long_actions": long_actions,
            "long_watch_buckets": long_watch_buckets,
            "long_mask": long_mask,
            "click": click,
            "like": like,
            "follow": follow,
            "watch_seconds": watch_seconds,
        }
