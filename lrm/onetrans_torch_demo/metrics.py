from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)


def compute_recommendation_metrics(
    labels: Dict[str, np.ndarray],
    predictions: Dict[str, np.ndarray],
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}

    for name in ("click", "like", "follow"):
        target = labels[name]
        probability = np.clip(predictions[name], 1e-7, 1.0 - 1e-7)
        has_both_classes = np.unique(target).size == 2
        # AUC 在单类别切片上没有数学定义，明确记录 NaN。
        metrics[f"{name}/auc"] = (
            float(roc_auc_score(target, probability))
            if has_both_classes
            else float("nan")
        )
        # 无正例时 AP 定义为 0；全为正例时 AP 为 1，避免 sklearn 告警。
        if target.sum() == 0:
            metrics[f"{name}/prauc"] = 0.0
        elif target.sum() == target.size:
            metrics[f"{name}/prauc"] = 1.0
        else:
            metrics[f"{name}/prauc"] = float(
                average_precision_score(target, probability)
            )
        # 显式指定完整标签空间，使单类别验证切片仍能计算 LogLoss。
        metrics[f"{name}/logloss"] = float(
            log_loss(target, probability, labels=[0.0, 1.0])
        )

    watch_target = labels["watch_seconds"]
    watch_prediction = predictions["watch_seconds"]
    metrics["watch/mae_seconds"] = float(
        mean_absolute_error(watch_target, watch_prediction)
    )
    metrics["watch/rmse_seconds"] = float(
        mean_squared_error(watch_target, watch_prediction) ** 0.5
    )
    metrics["watch/within_30s"] = float(
        (np.abs(watch_target - watch_prediction) <= 30.0).mean()
    )
    return metrics
