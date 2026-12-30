from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from .config import ModelConfig


def watch_seconds_to_levels(
    watch_seconds: torch.Tensor, config: ModelConfig
) -> Tuple[torch.Tensor, torch.Tensor]:
    """把观看秒数转成 CORAL 累积有序标签。

    例如 bucket=3 时，说明目标跨过了阈值 0、1、2，因此 levels 前 3 位为 1：
    [1, 1, 1, 0, ..., 0]。
    """
    bucket = torch.div(
        watch_seconds,
        config.watch_bucket_seconds,
        rounding_mode="floor",
    ).long()
    bucket = bucket.clamp(0, config.watch_num_classes - 1)
    threshold_index = torch.arange(
        config.watch_num_thresholds, device=watch_seconds.device
    )
    levels = threshold_index.unsqueeze(0) < bucket.unsqueeze(1)
    return bucket, levels.to(watch_seconds.dtype)


def ordinal_logits_to_seconds(
    ordinal_logits: torch.Tensor, config: ModelConfig
) -> torch.Tensor:
    """由 P(y>k) 的总和恢复期望观看时长，输出单位为秒。"""
    expected_bucket = torch.sigmoid(ordinal_logits).sum(dim=-1)
    return (expected_bucket * config.watch_bucket_seconds).clamp(
        0.0, float(config.max_watch_seconds)
    )


def compute_multitask_loss(
    output: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    config: ModelConfig,
    ordinal_weight: float = 0.5,
    # 专家均衡 loss 的权重。这里刻意设为 0.0：
    # 1) moe_balance_loss 仍由模型前向真实计算，output/details 中可观察其数值，
    #    方便学习 Router 概率如何做负载均衡；
    # 2) v98 的 SparsePerTokensAFFN 虽然定义了 get_gate_loss()，但 call() 最终
    #    返回固定的 0.0，生产训练总 loss 实际没有加入该项。
    # 若教学实验想观察均衡正则的效果，把这里改成一个小的正数（如 0.01）即可。
    moe_balance_weight: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """计算 3 个二分类损失、CORAL 序数损失与（权重为 0 的）MoE 均衡损失。"""
    binary_losses = {
        name: F.binary_cross_entropy_with_logits(
            output[f"{name}_logit"], batch[name].float()
        )
        for name in ("click", "like", "follow")
    }
    _, ordinal_levels = watch_seconds_to_levels(batch["watch_seconds"], config)
    ordinal_loss = F.binary_cross_entropy_with_logits(
        output["watch_ordinal_logits"], ordinal_levels
    )

    # 原始均衡 loss 始终存在；加权项在权重为 0 时数值为 0，不贡献有效梯度尺度。
    moe_balance_loss = output["moe_balance_loss"]
    moe_balance_weighted = moe_balance_weight * moe_balance_loss

    total_loss = (
        sum(binary_losses.values())
        + ordinal_weight * ordinal_loss
        + moe_balance_weighted
    )
    details = {
        **{f"{name}_loss": loss.detach().item() for name, loss in binary_losses.items()},
        "watch_ordinal_loss": ordinal_loss.detach().item(),
        # 同时暴露 raw loss、权重和加权后数值，避免“计算了但不知道是否生效”。
        "moe_balance_loss": moe_balance_loss.detach().item(),
        "moe_balance_weight": float(moe_balance_weight),
        "moe_balance_weighted_loss": moe_balance_weighted.detach().item(),
        "total_loss": total_loss.detach().item(),
    }
    return total_loss, details
