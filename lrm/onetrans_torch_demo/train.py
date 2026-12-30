from __future__ import annotations

import argparse
import random
import time
from collections import defaultdict
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import ModelConfig
from .data import MockShortVideoDataset
from .losses import compute_multitask_loss, ordinal_logits_to_seconds
from .metrics import compute_recommendation_metrics
from .model import ShortVideoOneTrans


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 PyTorch OneTrans demo")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train-samples", type=int, default=512)
    parser.add_argument("--valid-samples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-blocks", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="使用极小数据快速验证训练闭环。",
    )
    return parser.parse_args()


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def move_batch(
    batch: Dict[str, torch.Tensor], device: torch.device
) -> Dict[str, torch.Tensor]:
    return {name: tensor.to(device) for name, tensor in batch.items()}


def parameter_count(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


@torch.no_grad()
def evaluate(
    model: ShortVideoOneTrans,
    loader: DataLoader,
    config: ModelConfig,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    labels = defaultdict(list)
    predictions = defaultdict(list)
    loss_values = []

    for batch in loader:
        batch = move_batch(batch, device)
        output = model(batch)
        loss, _ = compute_multitask_loss(output, batch, config)
        loss_values.append(loss.item())

        for name in ("click", "like", "follow"):
            labels[name].append(batch[name].detach().cpu().numpy())
            predictions[name].append(
                torch.sigmoid(output[f"{name}_logit"]).detach().cpu().numpy()
            )
        labels["watch_seconds"].append(
            batch["watch_seconds"].detach().cpu().numpy()
        )
        predictions["watch_seconds"].append(
            ordinal_logits_to_seconds(
                output["watch_ordinal_logits"], config
            ).detach().cpu().numpy()
        )

    label_array = {name: np.concatenate(value) for name, value in labels.items()}
    prediction_array = {
        name: np.concatenate(value) for name, value in predictions.items()
    }
    metrics = compute_recommendation_metrics(label_array, prediction_array)
    metrics["valid/loss"] = float(np.mean(loss_values))
    return metrics


def print_metrics(metrics: Dict[str, float]) -> None:
    for name in sorted(metrics):
        print(f"  {name:24s}: {metrics[name]:.6f}")


def main() -> None:
    args = parse_args()
    if args.quick:
        args.epochs = 1
        args.train_samples = 32
        args.valid_samples = 16
        args.batch_size = 4

    seed_everything(args.seed)
    device = choose_device(args.device)
    config = ModelConfig(num_blocks=args.num_blocks)

    train_dataset = MockShortVideoDataset(
        args.train_samples, config, seed=args.seed
    )
    valid_dataset = MockShortVideoDataset(
        args.valid_samples, config, seed=args.seed + 1_000_000
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = ShortVideoOneTrans(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )

    started_at = time.perf_counter()
    print(f"device={device}, parameters={parameter_count(model):,}")
    print(
        "shape contract: global=[B,6,128], long_seq=[B,1000,64], "
        f"blocks={config.num_blocks}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            output = model(batch)
            loss, _ = compute_multitask_loss(output, batch, config)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_loss += loss.item()

            if step == 1 or step % 20 == 0:
                elapsed = time.perf_counter() - started_at
                print(
                    f"epoch={epoch} step={step}/{len(train_loader)} "
                    f"loss={loss.item():.5f} elapsed={elapsed:.1f}s"
                )

        metrics = evaluate(model, valid_loader, config, device)
        elapsed = time.perf_counter() - started_at
        print(
            f"\nEpoch {epoch} finished: "
            f"train_loss={epoch_loss / len(train_loader):.6f}, "
            f"elapsed={elapsed:.1f}s"
        )
        print_metrics(metrics)
        print()


if __name__ == "__main__":
    main()
