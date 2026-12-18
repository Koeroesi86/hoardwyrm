"""CPU checks for the GitHub commit collector, on a local repository (no network): python tests/github-test.py"""

import importlib.util
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

from filters import BenchmarkIndex, isEvalRepo

SPEC = importlib.util.spec_from_file_location("dataGithub", SCRIPTS / "data-github.py")
github = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = github  # dataclasses look their module up
SPEC.loader.exec_module(github)

MIT = """MIT License

Copyright (c) 2020 Example Authors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software, to deal in the Software without
restriction. The above copyright notice and this permission notice shall be included in all copies.
"""
# a name that is not held out for evaluation
REPO = next(name for name in (f"someone/project{number}" for number in range(100)) if not isEvalRepo(name))
CODE = "def total(values):\n    result = 0\n    for value in values:\n        result += value\n    return result\n"


class CollectorTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.source = root / "source"
        self.store = github.Store(root / "data", root / "filtered", root / "github-repos.md", root / "excluded-repos.txt")
        self.source.mkdir()
        self.git("init", "-q", "-b", "main")
        self.commit("Initial import of the project", {"LICENSE": MIT, "total.py": CODE})

    def git(self, *args):
        identity = ["-c", "user.name=A Person", "-c", "user.email=person@somewhere.com", "-c", "commit.gpgsign=false"]
        return subprocess.run(["git", *identity, "-C", str(self.source), *args], check=True, capture_output=True, text=True).stdout

    def commit(self, message, files):
        for path, text in files.items():
            (self.source / path).write_text(text)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD").strip()

    def scan(self, state):
        info = {"language": "python", "stars": 500}
        return github.scanRepo(self.store, state, REPO, info, str(self.source), BenchmarkIndex([]), 100, math.inf)

    def records(self):
        return github.readRecords(self.store.records(REPO))

    def testKeepsUsefulCommitsAndCreditsTheRepository(self):
        kept = self.commit("Fix total for missing values\n\nSkip them, because summing None raises.\n\nSigned-off-by: A Person <person@somewhere.com>",
                           {"total.py": CODE.replace("result += value", "result += value or 0"),
                            "test_total.py": "from total import total\n\n\ndef test_missing():\n    assert total([None, 1]) == 1\n"})
        self.commit("Add a docstring to total\n\nCo-Authored-By: Claude <noreply@anthropic.com>", {"total.py": f'"""Sum."""\n{CODE}'})
        self.commit("wip", {"total.py": CODE})
        self.commit("Bump the version of the package", {"total.py": f"{CODE}\nVERSION = 2\n"})
        state = {}
        self.assertEqual(self.scan(state), "done: 1 commits kept of 4 new")
        self.assertEqual(state[REPO]["drops"], {"ai-marked": 1, "vague-message": 1, "bump": 1})
        record = self.records()[0]
        self.assertEqual(record["sha"], kept)
        self.assertIn("Commit message: Fix total for missing values", record["content"])
        self.assertIn("+def test_missing():", record["content"])
        self.assertNotIn("person@somewhere.com", record["content"])
        self.assertNotIn("A Person", record["content"])
        self.assertGreater(record["score"], 0.6)
        github.writeCredits(self.store, state)
        self.assertIn("Copyright (c) 2020 Example Authors", self.store.credits.read_text())

    def testRescansOnlyNewCommits(self):
        self.commit("Handle an empty list of values", {"total.py": CODE.replace("result = 0", "result = 0.0")})
        state = {}
        self.scan(state)
        self.assertEqual(self.scan(state), "unchanged")
        self.commit("Accept any iterable of numbers", {"total.py": CODE.replace("(values)", "(values=())")})
        self.assertEqual(self.scan(state), "done: 2 commits kept of 1 new")

    def testContinuesAfterTheLastProcessedCommit(self):
        self.commit("Handle an empty list of values", {"total.py": CODE.replace("result = 0", "result = 0.0")})
        state = {}
        github.scanRepo(self.store, state, REPO, {"language": "python", "stars": 1}, str(self.source), BenchmarkIndex([]), 100, 0.0)
        self.assertEqual(state[REPO]["target"], self.git("rev-parse", "HEAD").strip())
        with self.store.records(REPO).open("a") as out:
            out.write('{"sha": "cut o')  # a crash in the middle of a write
        self.assertEqual(self.scan(state), "done: 1 commits kept of 1 new")
        self.assertIsNone(state[REPO]["target"])
        self.assertEqual(len(self.records()), 1)

    def testDropsCommitsMadeUnderAnotherLicense(self):
        self.commit("Start under the GPL for now", {"LICENSE": "GNU General Public License version 3"})
        self.commit("Handle an empty list of values", {"total.py": CODE.replace("result = 0", "result = 0.0")})
        state = {}
        self.assertEqual(self.scan(state), "skipped: license")
        self.commit("Relicense the project to MIT", {"LICENSE": MIT})
        self.scan(state)
        self.assertEqual(self.records(), [])
        self.assertEqual(state[REPO]["drops"]["other-license-at-commit"], 1)

    def testCutsALongFileToTheChangedRegions(self):
        long = "import math\n\n" + "".join(f"def value{index}():\n    return {index}\n\n" for index in range(900))
        self.commit("Add many value functions", {"values.py": long})
        self.commit("Fix the value in the middle of the file", {"values.py": long.replace("return 450\n", "return -450\n")})
        self.scan({})
        content = next(record["content"] for record in self.records() if record["path"] == "values.py")
        self.assertLessEqual(len(content), github.MAX_CHARS)
        context = content.split("Commit message:")[0]
        self.assertTrue(context.startswith("import math"))
        self.assertIn("def value450():", context)
        self.assertIn("# ...", context)
        self.assertNotIn("def value800():", context)

    def testNoticeAndVagueSubject(self):
        self.assertEqual(github.cleanNotice("\nCopyright (c) Jane Doe <jane@doe.dev> (https://doe.dev)\r"), "Copyright (c) Jane Doe (https://doe.dev)")
        self.assertTrue(github.VAGUE_SUBJECT.fullmatch("Update testing.py"))
        self.assertFalse(github.VAGUE_SUBJECT.fullmatch("Update testing.py to isolate environment variables"))

    def testExclusionDeletesTheDataAndTheCredit(self):
        self.commit("Handle an empty list of values", {"total.py": CODE.replace("result = 0", "result = 0.0")})
        state = {}
        self.scan(state)
        github.writeJson(self.store.data / "state.json", state)
        self.store.excluded.write_text(f"{REPO.split('/')[0]}/*  # removal request\n")
        self.assertEqual(github.purgeExcluded(self.store), [REPO])
        self.assertFalse(self.store.records(REPO).exists())
        self.assertNotIn(REPO, self.store.credits.read_text())
        self.assertEqual(github.repoSkipReason(REPO, github.excludedPatterns(self.store)), "excluded")

    def testImportRanksAndKeepsTheFilteredSchema(self):
        import pyarrow.parquet as pq

        self.commit("Handle an empty list of values", {"total.py": CODE.replace("result = 0", "result = 0.0")})
        self.commit("Fix totals of missing values\n\nSkip None, because summing it raises a TypeError in callers.",
                    {"total.py": CODE.replace("result += value", "result += value or 0")})
        self.scan({})
        self.assertEqual(github.importLanguage(self.store, "python", [REPO], 0.0, 10, math.inf), 2)
        table = pq.read_table(self.store.filtered / "python" / "github.parquet")
        self.assertEqual(table.column_names, ["hexsha", "language", "repo", "path", "licenses", "stars", "size", "split", "contentHash", "content"])
        self.assertIn("Fix totals", table["content"][0].as_py())
        self.assertTrue(table["repo"][0].as_py().startswith(f"commit:{REPO}@"))
        self.assertEqual(github.importLanguage(self.store, "python", [REPO], 0.0, 1, math.inf), 1)

    def testRecognisesOnlyAllowedLicenseTexts(self):
        self.assertEqual(github.identifyLicense(MIT), "MIT")
        self.assertEqual(github.identifyLicense("Apache License\nVersion 2.0, January 2004"), "Apache-2.0")
        self.assertIsNone(github.identifyLicense(f"{MIT}\nCommons Clause: you may not sell the Software."))
        self.assertIsNone(github.identifyLicense("All rights reserved."))
        self.assertFalse(github.fileLicenseAllowed("// SPDX-License-Identifier: GPL-2.0\n"))
        self.assertTrue(github.fileLicenseAllowed("// SPDX-License-Identifier: MIT OR Apache-2.0\n"))


if __name__ == "__main__":
    unittest.main()
