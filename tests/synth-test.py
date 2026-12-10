"""Checks for the synthetic data generators on made-up files (standard library only): python tests/synth-test.py"""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("datasynth", Path(__file__).resolve().parent.parent / "scripts" / "data-synth.py")
synth = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = synth
spec.loader.exec_module(synth)

PADDING = "".join(f"value_{number} = {number}\n" for number in range(20))
FILE = {"repo": "a/b", "path": "x.py", "split": "train", "licenses": ["MIT"], "content": PADDING + "def check(total):\n    return total == 3\n"}


def repository(split: str = "train", user: str = "result = computeTotal()\n") -> dict:
    return {"repo": "a/b", "split": split, "paths": ["lib.py", "main.py"], "contents": ["def computeTotal():\n    return 1\n", user + "# pad\n" * 3000]}


class BugFix(unittest.TestCase):
    def testOneLineIsBrokenAndTheFixIsShown(self) -> None:
        doc = synth.bugFix(FILE, "python")
        self.assertIn("\n    return total != 3\n", doc["content"])
        self.assertIn("# The bug is on line 22:\n# - return total != 3\n# + return total == 3\n", doc["content"])
        self.assertEqual((doc["licenses"], doc["repo"], doc["split"]), (["MIT"], "synth:bug-fix:a/b", "train"))
        self.assertEqual(synth.bugFix(FILE, "python"), doc)

    def testEvalRowsAndUnsafeLinesAreSkipped(self) -> None:
        self.assertIsNone(synth.bugFix({**FILE, "split": "eval"}, "python"))
        quoted = PADDING + '# a == b\nname = "a == b"\nx = 1  # y == 2\n'
        self.assertIsNone(synth.bugFix({**FILE, "content": quoted}, "python"))


class CompileError(unittest.TestCase):
    def testMessageComesFromTheCompilerAndTheFixRestoresTheLine(self) -> None:
        content = synth.compileError(FILE, "python")["content"]
        self.assertRegex(content, r"# error on line \d+: \w*Error: .+\n# Fix line \d+:\n# - .+\n# \+ .+\n$")

    def testFilesThatDoNotCompileAreSkipped(self) -> None:
        self.assertIsNone(synth.compileError({**FILE, "content": FILE["content"] + "print 'old'\n"}, "python"))


class FindDefinition(unittest.TestCase):
    def testAnswerPointsAtTheDefiningFile(self) -> None:
        content = synth.findDefinition(repository(), "python")["content"]
        self.assertTrue(content.endswith("# Question: `computeTotal` is used in main.py. Where is it defined?\n# Answer: lib.py, line 1: def computeTotal():\n"))

    def testNoQuestionWithoutAUseOrForEvalRepositories(self) -> None:
        self.assertIsNone(synth.findDefinition(repository(user="pass\n"), "python"))
        self.assertIsNone(synth.findDefinition(repository(split="eval"), "python"))

    def testNamesDefinedTwiceAreNotAsked(self) -> None:
        self.assertIsNone(synth.findDefinition(repository(user="class Other:\n    def computeTotal(self):\n        pass\n"), "python"))

    def testDefinitionPatternsPerLanguage(self) -> None:
        samples = {"python": "async def fetchRows():", "typescript": "export async function fetchRows() {", "rust": "pub(crate) fn fetchRows() {", "go": "func fetchRows() {"}
        for language, line in samples.items():
            self.assertEqual(list(synth.definitions([("f", line)], synth.LANGUAGES[language])), ["fetchRows"], language)

    def testLimit(self) -> None:
        self.assertEqual(len(synth.generate([FILE] * 5, synth.TASKS["bug-fix"], "python", 2)), 2)


def load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent.parent / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


COMMIT = {
    "commit": "a" * 40, "old_file": "x.py", "new_file": "x.py", "old_contents": "def add(a, b):\n    return a - b\n",
    "new_contents": "def add(a, b):\n    return a + b\n", "message": "Fix the sign in add", "license": "mit", "repos": "a/b",
}


class Commits(unittest.TestCase):
    def setUp(self) -> None:
        self.commits = load("datacommits", "data-commits.py")
        self.index = self.commits.BenchmarkIndex([])

    def build(self, record: dict) -> list[dict]:
        return list(self.commits.buildRows([record], "python", self.index, self.commits.Counter()))

    def testDocumentShowsTheMessageAndTheChange(self) -> None:
        self.assertFalse(self.commits.isEvalRepo("a/b"))
        [row] = self.build(COMMIT)
        self.assertIn("Commit message: Fix the sign in add", row["content"])
        self.assertIn("\n-    return a - b\n+    return a + b\n", row["content"])
        self.assertEqual(row["licenses"], ["MIT"])

    def testOtherLicensesAndEvalRepositoriesAreDropped(self) -> None:
        for license in ("agpl-3.0", "lgpl-2.1", "mpl-2.0", "unknown"):
            self.assertEqual(self.build({**COMMIT, "license": license}), [], license)
        evalRepo = next(name for name in (f"o/r{number}" for number in range(1000)) if self.commits.isEvalRepo(name))
        self.assertEqual(self.build({**COMMIT, "repos": f"a/b,{evalRepo}"}), [])


class Combine(unittest.TestCase):
    def testExtraTrainShardsAreLinkedBesideTheBaseOnes(self) -> None:
        combine = load("datacombine", "data-combine.py").combine
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("base/go/train-pack-0.bin", "base/go/eval-pack-0.bin", "extra/go/train-pack-0.bin", "extra/go/eval-pack-0.bin"):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(name)
            combine(root / "base", root / "extra", root / "out")
            self.assertEqual(sorted(path.name for path in (root / "out/go").iterdir()), ["eval-pack-0.bin", "train-extra-pack-0.bin", "train-pack-0.bin"])
            self.assertEqual((root / "out/go/train-extra-pack-0.bin").read_text(), "extra/go/train-pack-0.bin")


class Hashes(unittest.TestCase):
    def testSynthHashFitsTheDedupStage(self) -> None:
        self.assertLess(int(synth.bugFix(FILE, "python")["contentHash"], 16), 2**64)

    def testDocumentationIsNotUsedAsSourceCode(self) -> None:
        self.assertEqual(synth.generate([{**FILE, "repo": "docs:a/b#0"}], synth.TASKS["bug-fix"], "python", 5), [])


if __name__ == "__main__":
    unittest.main()
