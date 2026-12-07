"""Checks for the shard loader on small synthetic shards: python tests/loader-test.py"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from hoardwyrm.loader import LanguageStream, TrainSampler, evalWindows

TAG = 9


def writeShard(directory: Path, name: str, lengths: list[int]) -> None:
    """Documents of the given lengths; each starts with TAG and the rest counts up, so positions are recognisable."""
    directory.mkdir(parents=True, exist_ok=True)
    data = np.arange(100, 100 + sum(lengths), dtype=np.uint16)
    offsets = np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)])
    data[offsets[:-1]] = TAG
    data.tofile(directory / f"{name}.bin")
    np.save(directory / f"{name}.idx.npy", offsets)


class LoaderTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        writeShard(self.root / "go", "train-pack-00000", [10, 20, 200, 10])
        writeShard(self.root / "go", "train-pack-00001", [30, 30])
        writeShard(self.root / "go", "eval-pack-00000", [40, 40, 40])
        writeShard(self.root / "rust", "train-pack-00000", [50, 50])

    def tearDown(self):
        self.temporary.cleanup()

    def sampler(self, seed: int = 0) -> TrainSampler:
        return TrainSampler(self.root, {"go": 1, "rust": 1}, seqLen=16, seed=seed)

    def testSameStepGivesSameWindow(self):
        first, second = self.sampler(), self.sampler()
        for step in range(50):
            language, tokens = first.sample(step)
            again, repeated = second.sample(step)
            self.assertEqual(language, again)
            np.testing.assert_array_equal(tokens, repeated)

    def testWindowsHaveFullLengthAndMostlyStartWithTag(self):
        sampler = self.sampler()
        windows = [sampler.sample(step)[1] for step in range(300)]
        self.assertEqual({len(tokens) for tokens in windows}, {17})
        # only a window clamped to the end of a shard starts without the tag
        self.assertGreater([tokens[0] for tokens in windows].count(TAG) / len(windows), 0.8)

    def testSeedChangesTheSequence(self):
        first, second = self.sampler(0), self.sampler(1)
        self.assertTrue(any(not np.array_equal(first.sample(step)[1], second.sample(step)[1]) for step in range(10)))

    def testLanguageBlocksAreFixedAndUsed(self):
        sampler = self.sampler()
        self.assertEqual({sampler.languageAt(block) for block in range(50)}, {"go", "rust"})
        self.assertEqual([sampler.languageAt(block) for block in range(20)], [self.sampler().languageAt(block) for block in range(20)])
        self.assertEqual(sampler.sample(3, 0, "rust")[0], "rust")

    def testMinDocTokensSelectsLongDocuments(self):
        self.assertEqual(LanguageStream(self.root / "go", "train", seqLen=16, minDocTokens=100).size, 200)

    def testShardsTooShortAreRejected(self):
        with self.assertRaises(ValueError):
            LanguageStream(self.root / "rust", "train", seqLen=1000)

    def testEvalWindowsAreFixed(self):
        stream = LanguageStream(self.root / "go", "eval", seqLen=16)
        first, second = evalWindows(stream, 3), evalWindows(stream, 3)
        np.testing.assert_array_equal(np.stack(first), np.stack(second))
        self.assertEqual([window[0] for window in first], [TAG] * 3)


if __name__ == "__main__":
    unittest.main()
