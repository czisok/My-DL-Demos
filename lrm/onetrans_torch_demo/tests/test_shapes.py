import torch
from torch.utils.data import DataLoader

from onetrans_torch_demo.config import ModelConfig
from onetrans_torch_demo.data import MockShortVideoDataset
from onetrans_torch_demo.losses import (
    compute_multitask_loss,
    ordinal_logits_to_seconds,
)
from onetrans_torch_demo.model import PerTokenSparseMoE, ShortVideoOneTrans


def test_forward_shapes_and_backward():
    config = ModelConfig(num_blocks=2)
    batch = next(
        iter(
            DataLoader(
                MockShortVideoDataset(2, config),
                batch_size=2,
                shuffle=False,
            )
        )
    )
    model = ShortVideoOneTrans(config)
    output = model(batch)

    assert output["global_tokens"].shape == (2, 6, config.token_dim)
    assert output["long_sequence"].shape == (
        2,
        config.long_seq_len,
        config.long_seq_dim,
    )
    assert output["click_logit"].shape == (2,)
    assert output["like_logit"].shape == (2,)
    assert output["follow_logit"].shape == (2,)
    assert output["watch_ordinal_logits"].shape == (
        2,
        config.watch_num_thresholds,
    )

    # 有序阈值递增，所以 P(y>k) 必须随 k 单调不增。
    probabilities = torch.sigmoid(output["watch_ordinal_logits"])
    assert torch.all(probabilities[:, 1:] <= probabilities[:, :-1] + 1e-6)

    watch_prediction = ordinal_logits_to_seconds(
        output["watch_ordinal_logits"], config
    )
    assert torch.all((watch_prediction >= 0) & (watch_prediction <= 600))

    # 专家均衡 loss 始终被计算为有限非负标量。
    assert output["moe_balance_loss"].shape == ()
    assert torch.isfinite(output["moe_balance_loss"])
    assert output["moe_balance_loss"] >= 0

    loss, details = compute_multitask_loss(output, batch, config)
    assert torch.isfinite(loss)
    assert "watch_ordinal_loss" in details
    # 教学 demo 与 v98 对齐：均衡 loss 保留计算，但总损失权重为 0。
    assert details["moe_balance_weight"] == 0.0
    assert details["moe_balance_weighted_loss"] == 0.0
    assert "moe_balance_loss" in details
    loss.backward()

    # 证明长序列 embedding/投影确实位于反向传播路径上。
    gradient = model.long_input_proj.weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0


def test_per_token_moe_matches_v98_routing():
    # 每个位置：3 个动态专家中 argmax 选 1（权重 2*p）+ 1 个常驻专家（权重 1）。
    moe = PerTokenSparseMoE(num_tokens=6, dim=32, num_experts=4)
    x = torch.randn(2, 6, 32)

    gates = moe.routing_gates(x)
    assert gates.shape == (2, 6, 4)

    # 常驻专家（最后一个）恒为 1。
    assert torch.all(gates[..., 3] == 1.0)
    # 前 3 个动态专家中每行恰有一个非零权重，且等于 2*max(softmax(logits))。
    dynamic_gates = gates[..., :3]
    nonzero_count = (dynamic_gates != 0).sum(dim=-1)
    assert torch.all(nonzero_count == 1)

    out, balance_loss = moe(x)
    assert out.shape == (2, 6, 32)
    assert torch.isfinite(out).all()
    assert balance_loss.shape == ()
    assert torch.isfinite(balance_loss)
    assert balance_loss >= 0
