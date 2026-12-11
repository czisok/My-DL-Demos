"""Train the compact OneTrans reproductions on synthetic short-video data."""

from __future__ import annotations

import argparse
import random
import time
from typing import Dict

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, random_split

from onetrans_repro import (
    OneTransGSRMini,
    OneTransRanker,
    OneTransV2Mini,
    SyntheticRankingDataset,
    SyntheticSlateDataset,
    VocabConfig,
)
from onetrans_repro.models import count_parameters


def move(batch: Dict[str, Tensor], device: torch.device) -> Dict[str, Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def binary_accuracy(logit: Tensor, target: Tensor) -> float:
    return ((logit.sigmoid() >= 0.5) == target.bool()).float().mean().item()


def train_ranker(
    model: OneTransRanker,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    for batch in loader:
        batch = move(batch, device)
        outputs = model(batch)
        loss = model.loss(outputs, batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        total_acc += binary_accuracy(outputs["click_logit"], batch["click"])
    return total_loss / len(loader), total_acc / len(loader)


def train_v2(
    model: OneTransV2Mini,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    for batch in loader:
        batch = move(batch, device)
        outputs = model(batch)
        loss, _ = model.loss(outputs, batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        total_acc += binary_accuracy(outputs["finerank_logits"][:, 0], batch["click"])
    return total_loss / len(loader), total_acc / len(loader)


def train_gsr(
    model: OneTransGSRMini,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_token_acc = 0.0
    for batch in loader:
        batch = move(batch, device)
        logits = model(batch, batch["target_slate"])
        loss = model.loss(logits, batch["target_slate"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        total_token_acc += (
            (logits.argmax(dim=-1) == batch["target_slate"]).float().mean().item()
        )
    return total_loss / len(loader), total_token_acc / len(loader)


def run(
    name: str,
    epochs: int,
    batch_size: int,
    samples: int,
    device: torch.device,
) -> None:
    vocab = VocabConfig()
    if name == "onetrans":
        dataset = SyntheticRankingDataset(samples, vocab=vocab)
        model: nn.Module = OneTransRanker(vocab=vocab)
        step = train_ranker
    elif name == "v2":
        dataset = SyntheticRankingDataset(samples, vocab=vocab)
        model = OneTransV2Mini(vocab=vocab)
        step = train_v2
    elif name == "gsr":
        dataset = SyntheticSlateDataset(max(samples // 2, 64), vocab=vocab)
        model = OneTransGSRMini(vocab=vocab)
        step = train_gsr
    else:
        raise ValueError(f"unknown model: {name}")

    train_size = max(1, int(len(dataset) * 0.9))
    eval_size = len(dataset) - train_size
    train_set, _ = random_split(
        dataset,
        [train_size, eval_size],
        generator=torch.Generator().manual_seed(2026),
    )
    loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    print(
        f"model={name} params={count_parameters(model):,} "
        f"samples={len(train_set)} device={device}"
    )
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        loss, metric = step(model, loader, optimizer, device)
        elapsed = time.perf_counter() - started
        print(
            f"epoch={epoch:02d} loss={loss:.4f} "
            f"train_accuracy={metric:.4f} elapsed={elapsed:.2f}s"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=["onetrans", "v2", "gsr", "all"], default="all"
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    random.seed(2026)
    torch.manual_seed(2026)
    device = torch.device(args.device)
    names = ["onetrans", "v2", "gsr"] if args.model == "all" else [args.model]
    for name in names:
        run(name, args.epochs, args.batch_size, args.samples, device)


if __name__ == "__main__":
    main()
