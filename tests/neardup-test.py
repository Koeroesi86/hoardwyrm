"""Checks for the near-duplicate measurement on made-up files: python tests/neardup-test.py"""

import importlib.util
import sys
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "data-neardup.py"
spec = importlib.util.spec_from_file_location("neardup", SCRIPT)
neardup = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = neardup
spec.loader.exec_module(neardup)


def source(name: str, lines: int = 100) -> str:
    return "\n".join(f"def {name}{index}(x):\n    return x + {name}_value_{index}" for index in range(lines))


def edited(content: str) -> str:
    return content + "\n# one added comment"


FILES = [
    ("a/one", "lib.py", "train", source("alpha")),
    ("b/two", "lib.py", "train", edited(source("alpha"))),
    ("c/three", "copy.py", "eval", source("alpha")),
    ("d/four", "other.py", "train", source("beta")),
    ("e/five", "third.py", "eval", source("gamma")),
    ("f/six", "tiny.py", "train", "x = 1"),
]


class NearDupTest(unittest.TestCase):
    def setUp(self):
        self.result = neardup.describe(neardup.pickFiles(FILES, sample=1), threshold=0.8)

    def testCountsFiles(self):
        self.assertEqual((self.result["filesRead"], self.result["shortFiles"], self.result["filesPicked"]), (6, 1, 5))

    def testFindsTheCopies(self):
        self.assertAlmostEqual(self.result["redundantFileShare"], 2 / 5)
        self.assertEqual(self.result["largestClusters"][0]["files"], 3)
        self.assertEqual(len(self.result["largestClusters"]), 1)

    def testCopiesAcrossRepositoriesAndSplits(self):
        self.assertEqual(self.result["otherRepoShare"], 1.0)
        self.assertAlmostEqual(self.result["evalWithTrainCopyShare"], 1 / 2)

    def testSamplingKeepsCopiesTogether(self):
        copies = [("r/" + str(index), "f.py", "train", source("delta")) for index in range(2)]
        picked = [len(neardup.pickFiles(copies, sample=sample).sizes) for sample in range(1, 30)]
        self.assertTrue(set(picked) <= {0, 2})

    def testNothingPicked(self):
        result = neardup.describe(neardup.pickFiles([], sample=1), threshold=0.8)
        self.assertEqual((result["filesPicked"], result["redundantFileShare"]), (0, 0.0))


if __name__ == "__main__":
    unittest.main()
