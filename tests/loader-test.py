"""Checks for the shard loader on small synthetic shards: python tests/loader-test.py"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from hoardwyrm.loader import SIGNALS, LanguageStream, TrainSampler, evalWindows, qualityMarks

TAG = 9


def writeShard(directory: Path, name: str, lengths: list[int]) -> None:
    """Documents of the given lengths; each starts with TAG and the rest counts up, so positions are recognisable."""
    directory.mkdir(parents=True, exist_ok=True)
    data = np.arange(100, 100 + sum(lengths), dtype=np.uint16)
    offsets = np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)])
    data[offsets[:-1]] = TAG
    data.tofile(directory / f"{name}.bin")
    np.save(directory / f"{name}.idx.npy", offsets)


def markDocs(directory: Path, name: str, marks: list[bool]) -> None:
    np.save(directory / f"{name}.docs.npy", np.array(marks))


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

    def docsRoot(self) -> Path:
        """One shard: a code document and then a documentation document; tokens from 500 on are documentation."""
        writeShard(self.root / "docs" / "go", "train-pack-00000", [400, 400])
        markDocs(self.root / "docs" / "go", "train-pack-00000", [False, True])
        return self.root / "docs"

    def docsFraction(self, share: float) -> float:
        sampler = TrainSampler(self.docsRoot(), {"go": 1}, seqLen=16, docsShare=share)
        return sum(int(sampler.sample(step)[1][1]) >= 500 for step in range(400)) / 400

    def testDocsShareRaisesTheShareOfDocumentation(self):
        self.assertAlmostEqual(self.docsFraction(0.0), 0.5, delta=0.1)
        self.assertAlmostEqual(self.docsFraction(0.5), 0.75, delta=0.1)
        self.assertEqual(self.docsFraction(1.0), 1.0)

    def testNoDocsShareNeedsNoMarksAndKeepsTheWindows(self):
        plain, zero = self.sampler(), TrainSampler(self.root, {"go": 1, "rust": 1}, seqLen=16, docsShare=0.0)
        for step in range(50):
            np.testing.assert_array_equal(plain.sample(step)[1], zero.sample(step)[1])

    def testDocsShareWithoutMarksIsRejected(self):
        with self.assertRaisesRegex(ValueError, "rebuild the shards"):
            TrainSampler(self.root, {"go": 1}, seqLen=16, docsShare=0.1)

    def qualityRoot(self) -> Path:
        """A plain, a good and a documentation document; tokens 500-899 are the good one, 900 on documentation."""
        directory = self.root / "quality" / "go"
        writeShard(directory, "train-pack-00000", [400, 400, 400])
        markDocs(directory, "train-pack-00000", [False, False, True])
        np.save(directory / "train-pack-00000.signals.npy", np.array([(99, False, True), (10, True, False), (0, False, False)], dtype=SIGNALS))
        return self.root / "quality"

    def testQualityNeedsStarsAndTests(self):
        np.save(self.root / "go" / "train-pack-00000.signals.npy", np.array([(10, True, False), (9, True, True), (99, False, True), (50, True, True)], dtype=SIGNALS))
        self.assertEqual(qualityMarks(self.root / "go" / "train-pack-00000.bin").tolist(), [True, False, False, True])

    def testQualityAndDocsSharesAddUp(self):
        sampler = TrainSampler(self.qualityRoot(), {"go": 1}, seqLen=16, docsShare=0.25, qualityShare=0.75)
        firsts = [int(sampler.sample(step)[1][1]) for step in range(400)]
        self.assertEqual([token for token in firsts if token < 500], [])
        self.assertAlmostEqual(sum(token >= 900 for token in firsts) / 400, 0.25, delta=0.08)

    def testQualityShareWithoutSignalsIsRejected(self):
        with self.assertRaisesRegex(ValueError, "rebuild the shards"):
            TrainSampler(self.root, {"go": 1}, seqLen=16, qualityShare=0.1)

    def testRetrievalShareChangesOnlyTheDrawnWindows(self):
        plain = self.sampler()
        planted = TrainSampler(self.root, {"go": 1, "rust": 1}, seqLen=16, retrievalShare=0.5, plant=lambda tokens, language, rng: tokens * 0)
        pairs = [(plain.sample(step)[1], planted.sample(step)[1]) for step in range(200)]
        changed = [after for before, after in pairs if not np.array_equal(before, after)]
        self.assertTrue(all(not after.any() for after in changed))
        self.assertTrue(70 < len(changed) < 130)

    def testRetrievalShareNeedsAPlanter(self):
        with self.assertRaises(ValueError):
            TrainSampler(self.root, {"go": 1}, seqLen=16, retrievalShare=0.5)

    def testEvalWindowsAreFixed(self):
        stream = LanguageStream(self.root / "go", "eval", seqLen=16)
        first, second = evalWindows(stream, 3), evalWindows(stream, 3)
        np.testing.assert_array_equal(np.stack(first), np.stack(second))
        self.assertEqual([window[0] for window in first], [TAG] * 3)


if __name__ == "__main__":
    unittest.main()
