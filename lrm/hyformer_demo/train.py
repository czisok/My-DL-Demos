from __future__ import annotations

import argparse
import random
import time
from collections.abc import Mapping

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from hyformer import (
    FeatureConfig,
    HyFormer,
    ModelConfig,
    SyntheticShortVideoDataset,
    collate_short_video_batch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the educational short-video HyFormer."
    )
    parser.add_argument("--num-samples", type=int, default=4_096)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--num-blocks", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument(
        "--sequence-encoder",
        choices=("transformer", "swiglu"),
        default="transformer",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="auto",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def move_to_device(value: object, device: torch.device) -> object:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, Mapping):
        return {
            key: move_to_device(nested, device)
            for key, nested in value.items()
        }
    return value


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Compute ROC-AUC with average ranks for tied predictions."""

    positives = labels == 1
    negatives = labels == 0
    num_positive = int(positives.sum())
    num_negative = int(negatives.sum())
    if num_positive == 0 or num_negative == 0:
        return float("nan")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end

    positive_rank_sum = ranks[positives].sum()
    return float(
        (
            positive_rank_sum
            - num_positive * (num_positive + 1) / 2.0
        )
        / (num_positive * num_negative)
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    labels: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    for batch in loader:
        batch = move_to_device(batch, device)
        logits = model(batch)
        targets = batch["label"]
        loss = criterion(logits, targets)
        total_loss += loss.item() * targets.shape[0]
        labels.append(targets.detach().cpu().numpy())
        probabilities.append(torch.sigmoid(logits).detach().cpu().numpy())
    all_labels = np.concatenate(labels)
    all_probabilities = np.concatenate(probabilities)
    return (
        total_loss / len(loader.dataset),
        binary_auc(all_labels, all_probabilities),
    )


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = choose_device(args.device)

    feature_config = FeatureConfig()
    model_config = ModelConfig(
        embedding_dim=args.embedding_dim,
        num_heads=args.num_heads,
        num_blocks=args.num_blocks,
        sequence_encoder=args.sequence_encoder,
    )
    dataset = SyntheticShortVideoDataset(
        num_samples=args.num_samples,
        feature_config=feature_config,
        seed=args.seed,
    )
    train_size = int(len(dataset) * 0.8)
    validation_size = len(dataset) - train_size
    train_dataset, validation_dataset = random_split(
        dataset,
        [train_size, validation_size],
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_short_video_batch,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_short_video_batch,
    )

    model = HyFormer(feature_config, model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-5
    )
    criterion = nn.BCEWithLogitsLoss()
    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )

    print(
        f"device={device} samples={len(dataset)} "
        f"parameters={parameter_count:,}"
    )
    training_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start = time.perf_counter()
        running_loss = 0.0
        seen_samples = 0
        for batch in train_loader:
            batch = move_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            targets = batch["label"]
            loss = criterion(logits, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running_loss += loss.item() * targets.shape[0]
            seen_samples += targets.shape[0]

        validation_loss, validation_auc = evaluate(
            model, validation_loader, device, criterion
        )
        epoch_elapsed = time.perf_counter() - epoch_start
        total_elapsed = time.perf_counter() - training_start
        print(
            f"epoch={epoch:02d} "
            f"train_loss={running_loss / seen_samples:.4f} "
            f"val_loss={validation_loss:.4f} "
            f"val_auc={validation_auc:.4f} "
            f"epoch_elapsed={epoch_elapsed:.1f}s "
            f"total_elapsed={total_elapsed:.1f}s"
        )


if __name__ == "__main__":
    main()
