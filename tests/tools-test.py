"""CPU checks for the eval and checkpoint tools: python tests/tools-test.py"""

import argparse
import importlib.util
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from dataclasses import asdict, replace
from tokenizers.pre_tokenizers import ByteLevel

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

from hoardwyrm.experts import isOptional, loadWeights
from hoardwyrm.model import PRESETS, Model, ModelConfig
from hoardwyrm.sandbox import sandboxCommand
from hoardwyrm.tasks import cutAtStop, program


def loadScript(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", ""), SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tinyModel(**options) -> Model:
    return Model(ModelConfig(**PRESETS["tiny"], **options))


class ToolsTest(unittest.TestCase):
    def testCompletionIsCutAtTheFirstStop(self):
        self.assertEqual(cutAtStop("a\nprint(1)\ndef b", ["\ndef ", "\nprint"]), "a")
        self.assertEqual(program({"prompt": "p:", "tests": "t", "stop": ["#"]}, "body#rest"), "p:body\nt")

    def testCheckRunsReferenceSolutionsAndReportsFailures(self):
        evalPass = loadScript("eval-pass")
        rows = [{"task_id": name, "prompt": "p:", "test": "t", "entry_point": "f", "canonical_solution": name} for name in ("good", "bad")]
        ran = []
        evalPass.requireRunner = lambda language, toolchains: None
        evalPass.readTasks = lambda path: [evalPass.humanEvalTask(row) for row in rows]
        evalPass.passes = lambda language, source, toolchains: ran.append(source) or "good" in source
        self.assertEqual(evalPass.checkLanguage("python", argparse.Namespace(limit=None, toolchain=[])), ["bad"])
        self.assertEqual(ran[0], "p:good\nt\ncheck(f)\n")

    def testSandboxHasNoNetworkAndOnlyTheWorkDirectoryIsWritable(self):
        command = sandboxCommand(Path("/some/dir"), "true", [])
        self.assertIn("--unshare-all", command)
        self.assertEqual([command[i + 1] for i, part in enumerate(command) if part == "--bind"], ["/some/dir"])

    def testAverageIsTheMeanInTheOriginalType(self):
        average = loadScript("average-checkpoints").average
        result = average([{"w": torch.tensor([1.0, 3.0], dtype=torch.bfloat16)}, {"w": torch.tensor([3.0, 5.0], dtype=torch.bfloat16)}])
        self.assertEqual(result["w"].dtype, torch.bfloat16)
        self.assertEqual(result["w"].tolist(), [2.0, 4.0])

    def testOptionsAddOnlyOptionalWeights(self):
        plain = set(tinyModel(nExperts=2, residentExperts=1).state_dict())
        extended = set(tinyModel(nExperts=2, residentExperts=1, adapterRank=4, mtpHeads=2).state_dict())
        self.assertTrue(plain < extended)
        self.assertTrue(all(isOptional(name) for name in extended - plain))
        self.assertFalse(any(isOptional(name) for name in plain))

    def testNewAdaptersChangeNothing(self):
        model = tinyModel(nExperts=2, residentExperts=1, adapterRank=4)
        loadScript("train").initWeights(model, model.cfg.nLayers)
        ups = [weight for name, weight in model.state_dict().items() if name.endswith(("qUp.weight", "oUp.weight"))]
        self.assertTrue(ups)
        self.assertFalse(any(weight.any() for weight in ups))

    def testPlainCheckpointLoadsIntoAModelWithHeadsAndBack(self):
        loadWeights(tinyModel(mtpHeads=2), {"model": tinyModel().state_dict()})
        loadWeights(tinyModel(), {"model": tinyModel(mtpHeads=2).state_dict()})
        with self.assertRaises(ValueError):
            loadWeights(tinyModel(), {"model": {}})


class FakeEncoder:
    """One token per byte, so positions can be counted by hand."""

    tag = 1

    def encode(self, text: str) -> list[int]:
        return list(text.encode())

    def header(self, path: str) -> list[int]:
        return self.encode(f"\n### file: {path}\n")


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        self.script = loadScript("eval-retrieval")
        self.encoder = FakeEncoder()

    def testEveryLanguageHasATemplateThatFillsInBothNameAndValue(self):
        for language, template in self.script.TEMPLATES.items():
            needle = self.script.render(template.needle, "LIMIT_ABCDE", "12345")
            query = self.script.render(template.query, "LIMIT_ABCDE")
            self.assertIn("LIMIT_ABCDE", needle, language)
            self.assertIn("12345", needle, language)
            self.assertIn("LIMIT_ABCDE", query, language)
            self.assertNotIn("{name}", needle + query, language)
            self.assertNotIn("12345", query, language)

    def testCaseIsTheSameEveryTimeAndEndsWithItsValue(self):
        template = self.script.TEMPLATES["python"]
        first = self.script.makeCase(self.encoder, template, "python", 3)
        again = self.script.makeCase(self.encoder, template, "python", 3)
        other = self.script.makeCase(self.encoder, template, "python", 4)
        self.assertEqual(first, again)
        self.assertNotEqual(first.value, other.value)
        value = bytes(first.value).decode()
        self.assertRegex(value, r"^ \d{5}$")
        self.assertIn(value.strip(), bytes(first.needle).decode())

    def testValueIsNotInTheQuery(self):
        case = self.script.makeCase(self.encoder, self.script.TEMPLATES["rust"], "rust", 0)
        self.assertNotIn(bytes(case.value).decode().strip(), bytes(case.query).decode())

    def testSplitRefusesAValueThatMergesIntoTheQueryToken(self):
        class Merging(FakeEncoder):
            def encode(self, text: str) -> list[int]:
                return [0] if text.endswith("==") else super().encode(text)

        self.assertIsNone(self.script.splitValue(Merging(), "x ==", " 1"))

    def testNeedleGoesToTheFileBoundaryNearestTheDepth(self):
        files = [[10] * 10, [11] * 10, [12] * 10, [13] * 10]
        for depth, before in ((0.0, 0), (0.24, 1), (0.5, 2), (0.74, 3), (1.0, 4)):
            ids = self.script.assemble(1, files, [99, 99], depth, [7])
            self.assertEqual(ids[0], 1)
            self.assertEqual(ids[-1], 7)
            self.assertEqual(ids.index(99), 1 + 10 * before, depth)
            self.assertEqual(len(ids), 1 + 40 + 2 + 1)

    def testControlHasNoNeedleAndKeepsTheFilesAndQuery(self):
        files = [[10] * 10, [11] * 10]
        self.assertEqual(self.script.assemble(1, files, None, 0.5, [7]), [1, *[10] * 10, *[11] * 10, 7])

    def testHaystackFitsTheBudgetSkipsLongFilesAndWrapsAround(self):
        repos = [[("a.py", "x" * 50)], [("b.py", "y" * 10), ("c.py", "z" * 10)]]
        header = len(self.encoder.header("b.py"))
        files = self.script.haystackFiles(self.encoder, repos, 1, 2 * (header + 10) + 5, 100)
        self.assertEqual(len(files), 2)  # b and c fit; a (wrapped round) does not
        self.assertLessEqual(sum(map(len, files)), 2 * (header + 10) + 5)
        skipping = self.script.haystackFiles(self.encoder, repos, 0, 2 * (header + 10), header + 10)
        self.assertEqual(len(skipping), 2)  # a is longer than the limit

    def testHaystackStopsWithAnErrorWhenThereIsNotEnoughText(self):
        with self.assertRaises(SystemExit):
            self.script.haystackFiles(self.encoder, [[("a.py", "x")]], 0, 10_000, 10_000)

    def testScoreCountsExactWhenEveryTokenIsTheMostLikely(self):
        from hoardwyrm.generate import continuationScore
        from hoardwyrm.model import buildMasks

        model = tinyModel().eval()
        masks = buildMasks(128, model.cfg.window, torch.device("cpu"))
        prompt = list(range(1, 20))
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            hidden = model.encode(torch.tensor([prompt + [0] * 109]), masks)
            logits = torch.nn.functional.linear(hidden[0, len(prompt) - 1], model.embed.weight).float()
        best = int(logits.argmax())
        loss, exact = continuationScore(model, prompt, [best], masks, 128)
        self.assertTrue(exact)
        worst = int(logits.argmin())
        self.assertFalse(continuationScore(model, prompt, [worst], masks, 128)[1])
        self.assertGreater(continuationScore(model, prompt, [worst], masks, 128)[0], loss)


SAMPLE = "def add(first, second):\n    return first + second\n\n\nclass Counter:\n    total = 0\n"


class VocabTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json

        from tokenizers import Tokenizer

        from hoardwyrm.vocab import chooseIds, protectedTokens, trimTokenizer

        path = SCRIPTS.parent / "tokenizer" / "tokenizer.json"
        cls.spec = json.loads(path.read_text())
        cls.full = Tokenizer.from_file(str(path))
        counts = torch.zeros(len(cls.spec["model"]["vocab"]), dtype=torch.long).numpy()
        for index in cls.full.encode(SAMPLE, add_special_tokens=False).ids:
            counts[index] += 1
        cls.kept = chooseIds(counts, cls.spec, protectedTokens(["python"]), 1)
        cls.small = Tokenizer.from_str(json.dumps(trimTokenizer(cls.spec, cls.kept)))

    def testTrimmedTokenizerGivesTheOldIdsRenumbered(self):
        old = self.full.encode(SAMPLE, add_special_tokens=False).ids
        self.assertEqual(self.small.encode(SAMPLE, add_special_tokens=False).ids, [self.kept.index(index) for index in old])

    def testTextWithDroppedTokensStillRoundTrips(self):
        text = "fn main() { println!(\"héllo\"); }\n"
        ids = self.small.encode(text, add_special_tokens=False).ids
        self.assertEqual(self.small.decode(ids), text)
        self.assertLess(max(ids), len(self.kept))

    def testKeptSetHasControlTokensTagBytesAndMergeParts(self):
        names = {index: token for token, index in self.spec["model"]["vocab"].items()}
        kept = {names[index] for index in self.kept}
        self.assertTrue({"<|endoftext|>", "<|pad|>", "<|fim_middle|>", "<|lang:python|>"} <= kept)
        self.assertNotIn("<|lang:rust|>", kept)
        self.assertTrue(set(ByteLevel.alphabet()) <= kept)
        merges = {first + second: (first, second) for first, second in self.spec["model"]["merges"]}
        self.assertTrue(all(set(merges[token]) <= kept for token in kept if token in merges))
        self.assertLess(len(self.kept), 600)

    def testTrimmedModelGivesTheSameLogitsForTheKeptTokens(self):
        from hoardwyrm.vocab import lookupTable, trimCheckpoint
        from hoardwyrm.model import buildMasks

        config = ModelConfig(**PRESETS["tiny"], vocabSize=len(self.spec["model"]["vocab"]), checkpointing=False)
        torch.manual_seed(0)
        model = Model(config).eval()
        saved = {"config": asdict(config), "model": model.state_dict()}
        trimmed = trimCheckpoint(saved, self.kept)
        small = Model(replace(config, vocabSize=len(self.kept))).eval()
        small.load_state_dict(trimmed["model"])
        sample = self.full.encode(SAMPLE, add_special_tokens=False).ids
        ids = torch.tensor([sample + [sample[0]] * (128 - len(sample))])
        newIds = torch.from_numpy(lookupTable(self.kept, config.vocabSize, 0))[ids]
        masks = buildMasks(128, config.window, torch.device("cpu"))
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            before = F.linear(model.encode(ids, masks), model.embed.weight).float()
            after = F.linear(small.encode(newIds, masks), small.embed.weight).float()
        self.assertTrue(torch.equal(before[..., self.kept], after))
        self.assertEqual(trimmed["vocab"], self.kept)
        self.assertEqual(trimmed["config"]["vocabSize"], len(self.kept))

    def testCountsAddUpOverShards(self):
        import tempfile

        import numpy as np

        from hoardwyrm.vocab import countTokens

        with tempfile.TemporaryDirectory() as directory:
            for name, tokens in (("train-a.bin", [1, 2, 2]), ("train-b.bin", [2, 5]), ("eval-a.bin", [7])):
                np.array(tokens, dtype=np.uint16).tofile(Path(directory) / name)
            self.assertEqual(countTokens(Path(directory), 8).tolist(), [0, 1, 3, 0, 0, 1, 0, 0])
            self.assertEqual(countTokens(Path(directory), 8, ("eval",)).tolist(), [0, 0, 0, 0, 0, 0, 0, 1])


class RepoEvalTest(unittest.TestCase):
    def setUp(self):
        self.script = loadScript("eval-repo")
        self.encoder = FakeEncoder()

    def count(self, *contents):
        from collections import Counter

        return Counter(name for content in contents for name in self.script.identifiers(content))

    def testCrossIdentifiersAreNewToTheFileAndDefinedInFewOtherFiles(self):
        counts = self.count("fetchWidget(widgetStore)", "def widgetStore(): pass", "def fetchWidget(): pass", "return value", "return value", "return value", "return value", "return value")
        found = self.script.crossIdentifiers("x = fetchWidget(widgetStore, returned)", {"returned"}, counts)
        self.assertEqual(found, {"fetchWidget", "widgetStore"})
        self.assertEqual(self.script.crossIdentifiers("fetchWidget(1)", {"fetchWidget"}, counts), set())

    def testCommonWordsAreNotCrossFile(self):
        counts = self.count(*["internal helper"] * 6)
        self.assertEqual(self.script.crossIdentifiers("internal = 1", set(), counts), set())

    def testChooseLinePrefersACrossFileLineAndSkipsComments(self):
        import random

        body = "".join(f"value{n} = {n}\n" for n in range(12))
        content = body + "# helperRoutine(a)\n" + "result = useWidgetHelper(value1)\n" + "other = 5 + value2\n"
        counts = self.count(content, "def useWidgetHelper(): pass", "def helperRoutine(): pass")
        number, cross = self.script.chooseLine(content, counts, random.Random(0))
        self.assertTrue(cross)
        self.assertEqual(content.splitlines()[number], "result = useWidgetHelper(value1)")

    def testChooseLineFallsBackToAnyCodeLineAndGivesNothingForShortFiles(self):
        import random

        content = "".join(f"value{n} = {n}\n" for n in range(14))
        self.assertEqual(self.script.chooseLine(content, self.count(content), random.Random(0))[1], False)
        self.assertIsNone(self.script.chooseLine("x = 1\n" * 5, self.count("x"), random.Random(0)))

    def testCommonDepthCountsSharedLeadingDirectories(self):
        self.assertEqual(self.script.commonDepth("src/a/b.py", "src/a/c.py"), 2)
        self.assertEqual(self.script.commonDepth("src/x/b.py", "src/a/c.py"), 1)
        self.assertEqual(self.script.commonDepth("b.py", "src/a/c.py"), 0)

    def testSelectionKeepsTheOrderSkipsLongFilesAndFitsTheBudget(self):
        cache = self.script.FileCache(self.encoder)
        files = [("a.py", "a" * 10), ("big.py", "b" * 500), ("c.py", "c" * 10), ("d.py", "d" * 10)]
        chosen = self.script.selectFiles(cache, files, 80, 100)
        self.assertEqual(len(chosen), 3)
        self.assertEqual(chosen[0], self.encoder.header("a.py") + [97] * 10)
        self.assertLessEqual(sum(map(len, chosen)), 80)

    def testPromptsShareTheFilePartAndTheForeignContextMatchesTheRepoOne(self):
        task = self.script.Task(
            "src/a/main.py", "x = 1\n" * 3, "y = 2\n", False,
            (("src/a/near.py", "n" * 40), ("src/b/far.py", "f" * 40), ("top.py", "t" * 40)),
            (("other/one.py", "o" * 40), ("other/two.py", "p" * 40), ("other/three.py", "q" * 40)),
        )
        split = (self.encoder.encode(task.prefix), self.encoder.encode(task.line))
        made = self.script.prompts(self.encoder, self.script.FileCache(self.encoder), task, split, 4096)
        own = made["none"]
        self.assertEqual(made["repo"][-len(own) + 1 :], own[1:])
        self.assertEqual(made["foreign"][-len(own) + 1 :], own[1:])
        self.assertLessEqual(len(made["foreign"]), len(made["repo"]))
        self.assertGreater(len(made["foreign"]), len(own) + 40)
        near, far = (self.encoder.header(name) for name in ("src/a/near.py", "src/b/far.py"))
        text = bytes(made["repo"][1:]).decode()
        self.assertLess(text.index("src/b/far.py"), text.index("src/a/near.py"))
        self.assertLess(text.index("src/a/near.py"), text.index("src/a/main.py"))
        self.assertNotIn("other/", bytes(made["repo"][1:]).decode())
        self.assertIn("other/", bytes(made["foreign"][1:]).decode())


if __name__ == "__main__":
    unittest.main()
