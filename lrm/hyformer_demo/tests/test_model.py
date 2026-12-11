from __future__ import annotations

import torch

from hyformer import (
    FeatureConfig,
    HyFormer,
    ModelConfig,
    SyntheticShortVideoDataset,
    collate_short_video_batch,
)
from hyformer.model import QueryBoosting


def test_forward_backward_and_shapes() -> None:
    feature_config = FeatureConfig(
        sequence_lengths={"watch": 8, "like": 6, "skip": 6}
    )
    model_config = ModelConfig(
        embedding_dim=32,
        num_heads=4,
        num_blocks=2,
        dropout=0.0,
    )
    dataset = SyntheticShortVideoDataset(
        num_samples=4, feature_config=feature_config, seed=7
    )
    batch = collate_short_video_batch([dataset[index] for index in range(4)])
    model = HyFormer(feature_config, model_config)
    logits = model(batch)

    assert logits.shape == (4,)
    assert torch.isfinite(logits).all()

    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, batch["label"]
    )
    loss.backward()
    assert any(
        parameter.grad is not None
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def test_query_boosting_regroup_matches_paper_permutation() -> None:
    boosting = QueryBoosting(
        token_count=4, embedding_dim=8, dropout=0.0
    )
    tokens = torch.arange(32, dtype=torch.float32).reshape(1, 4, 8)
    regrouped = boosting.regroup_subspaces(tokens)

    # Output token 0 concatenates subspace 0 from every input token.
    expected_first = torch.tensor(
        [0.0, 1.0, 8.0, 9.0, 16.0, 17.0, 24.0, 25.0]
    )
    assert torch.equal(regrouped[0, 0], expected_first)


def test_invalid_embedding_dimension_is_rejected() -> None:
    try:
        HyFormer(model_config=ModelConfig(embedding_dim=40))
    except ValueError as error:
        assert "total token count" in str(error)
    else:
        raise AssertionError("Expected invalid token/channel split to fail")
