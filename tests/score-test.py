"""CPU checks for scripts/score-data.py: python tests/score-test.py"""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

from hoardwyrm.model import PRESETS, Model, ModelConfig, buildMasks

spec = importlib.util.spec_from_file_location("scoredata", SCRIPTS / "score-data.py")
scoreData = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoreData)

SEQ = 128
CPU = torch.device("cpu")


def causalAttention(q, k, v, block_mask=None, enable_gqa=False):
    """FlexAttention has no CPU backward; every sequence here fits inside the window, so plain causal is the same."""
    return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa)


class ScoreTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch("hoardwyrm.model.compiledFlexAttention", causalAttention)
        patcher.start()
        self.addCleanup(patcher.stop)
        torch.manual_seed(0)
        self.model = Model(ModelConfig(**PRESETS["tiny"], vocabSize=64, checkpointing=False)).eval()
        self.model.residualDtype = torch.float32
        self.masks = buildMasks(SEQ, self.model.cfg.window, CPU)
        rng = np.random.default_rng(0)
        self.target = [rng.integers(0, 8, SEQ + 1)]
        self.alike, self.unlike = rng.integers(0, 8, 300), rng.integers(32, 64, 300)

    def score(self, documents, step=1e-3, batch=2):
        original = [p.detach().clone() for p in self.model.parameters()]
        scoreData.useWeights(self.model, original)
        gradient, _ = scoreData.targetGradient(self.model, self.target, SEQ, self.masks, CPU)
        probe = scoreData.probeWeights(self.model, gradient, step)
        return scoreData.scoreDocuments(self.model, documents, original, probe, SEQ, batch, self.masks, CPU), original

    def testPiecesPredictEveryTokenOnce(self):
        parts = scoreData.pieces(np.arange(300), SEQ)
        self.assertEqual(np.concatenate([part[1:] for part in parts]).tolist(), list(range(1, 300)))

    def testDocumentsLikeTheTargetScoreAboveUnlikeOnes(self):
        (alike, unlike), original = self.score([self.alike, self.unlike])
        self.assertGreater(alike["score"], 0)
        self.assertGreater(alike["score"], unlike["score"])
        self.assertEqual(alike["tokens"], 299)
        self.assertTrue(all(p.data_ptr() == w.data_ptr() for p, w in zip(self.model.parameters(), original)))

    def testScoreDoesNotDependOnTheBatch(self):
        together, _ = self.score([self.alike, self.unlike], batch=4)
        alone, _ = self.score([self.alike, self.unlike], batch=1)
        for first, second in zip(together, alone):
            self.assertAlmostEqual(first["score"], second["score"], places=4)

    def testInterruptedLineIsDroppedOnResume(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scores.jsonl"
            path.write_text(json.dumps({"id": "a", "score": 1}) + '\n{"id": "b", "sc')
            self.assertEqual(scoreData.scoredKeys(path), {"a"})
            self.assertTrue(path.read_text().endswith("\n"))

    def testScoreRunResumesAndRefusesOtherSettings(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shards = root / "shards" / "go"
            shards.mkdir(parents=True)
            tokens = np.random.default_rng(1).integers(0, 64, 6 * 200).astype(np.uint16)
            tokens.tofile(shards / "train-0.bin")
            np.save(shards / "train-0.idx.npy", np.arange(7) * 200)
            torch.save({"config": {**self.model.cfg.__dict__}, "model": self.model.state_dict()}, root / "model.pt")
            options = ["score", "--checkpoint", str(root / "model.pt"), "--candidates", str(root / "shards"), "--target",
                       str(root / "shards"), "--target-pool", "all", "--target-windows", "2", "--seq-len", str(SEQ),
                       "--device", "cpu", "--out", str(root / "out.jsonl")]
            args = scoreData.parseArgs(options)
            args.run(args)
            first = (root / "out.jsonl").read_text()
            self.assertEqual(len(first.splitlines()), 6)
            args.run(args)
            self.assertEqual((root / "out.jsonl").read_text(), first)
            with self.assertRaises(SystemExit):
                scoreData.checkSettings(scoreData.parseArgs([*options, "--step", "0.5"]))

    def testAgreementOfIdenticalScoringsIsOne(self):
        scores = {str(number): number - 4.5 for number in range(10)}
        result = scoreData.agreement(scores, scores)
        self.assertAlmostEqual(result["rankCorrelation"], 1.0)
        self.assertEqual((result["topFifthShared"], result["sameSign"]), (1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
