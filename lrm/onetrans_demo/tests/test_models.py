from __future__ import annotations

import unittest

import torch
from torch.utils.data import DataLoader

from onetrans_repro import (
    OneTransGSRMini,
    OneTransRanker,
    OneTransV2Mini,
    SyntheticRankingDataset,
    SyntheticSlateDataset,
    VocabConfig,
)


class ModelShapeTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.vocab = VocabConfig()

    def test_onetrans_ranker(self) -> None:
        batch = next(
            iter(DataLoader(SyntheticRankingDataset(4, vocab=self.vocab), batch_size=4))
        )
        model = OneTransRanker(self.vocab, dim=32, num_layers=2)
        output = model(batch)
        self.assertEqual(output["click_logit"].shape, (4,))
        loss = model.loss(output, batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_onetrans_v2(self) -> None:
        batch = next(
            iter(DataLoader(SyntheticRankingDataset(4, vocab=self.vocab), batch_size=4))
        )
        model = OneTransV2Mini(self.vocab, dim=32, num_layers=1)
        output = model(batch)
        self.assertEqual(output["sid_logits"].shape, (4, 3, 32))
        self.assertEqual(output["prerank_logits"].shape, (4, 2))
        loss, parts = model.loss(output, batch)
        self.assertEqual(set(parts), {"retrieval", "prerank", "finerank", "kd"})
        loss.backward()

    def test_onetrans_gsr(self) -> None:
        batch = next(
            iter(
                DataLoader(
                    SyntheticSlateDataset(
                        3, pool_size=8, slate_length=4, vocab=self.vocab
                    ),
                    batch_size=3,
                )
            )
        )
        model = OneTransGSRMini(self.vocab, dim=32, num_layers=1)
        logits = model(batch, batch["target_slate"])
        self.assertEqual(logits.shape, (3, 4, 8))
        loss = model.loss(logits, batch["target_slate"])
        loss.backward()
        model.eval()
        slate = model.generate(batch, slate_length=4)
        self.assertEqual(slate.shape, (3, 4))
        for row in slate:
            self.assertEqual(len(set(row.tolist())), 4)


if __name__ == "__main__":
    unittest.main()
