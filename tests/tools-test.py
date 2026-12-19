"""CPU checks for the eval and checkpoint tools: python tests/tools-test.py"""

import argparse
import importlib.util
import sys
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F
from dataclasses import asdict, replace
from tokenizers.pre_tokenizers import ByteLevel

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

from hoardwyrm.encoding import Encoder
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

    def testSampledPassCountsATaskSolvedByAnySample(self):
        evalPass = loadScript("eval-pass")
        evalPass.useLanguage = lambda model, saved, language: None
        evalPass.readTasks = lambda path: [{"id": "first"}, {"id": "third"}, {"id": "never"}]
        passing = {"first": 0, "third": 3}
        evalPass.solves = lambda model, tokenizer, language, task, args, sample=0: passing.get(task["id"]) == sample
        result = evalPass.evaluate(None, {}, None, "python", argparse.Namespace(limit=None, samples=4, temperature=0.8))
        self.assertEqual(result["solved"], ["first"])
        self.assertEqual(result["solvedBySampling"], ["third"])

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
        for language, template in self.script.EVAL_TEMPLATES.items():
            needle = self.script.render(template.needle, "LIMIT_ABCDE", "12345")
            query = self.script.render(template.query, "LIMIT_ABCDE")
            self.assertIn("LIMIT_ABCDE", needle, language)
            self.assertIn("12345", needle, language)
            self.assertIn("LIMIT_ABCDE", query, language)
            self.assertNotIn("{name}", needle + query, language)
            self.assertNotIn("12345", query, language)

    def testCaseIsTheSameEveryTimeAndEndsWithItsValue(self):
        template = self.script.EVAL_TEMPLATES["python"]
        first = self.script.makeCase(self.encoder, template, "python", 3)
        again = self.script.makeCase(self.encoder, template, "python", 3)
        other = self.script.makeCase(self.encoder, template, "python", 4)
        self.assertEqual(first, again)
        self.assertNotEqual(first.value, other.value)
        value = bytes(first.value).decode()
        self.assertRegex(value, r"^ \d{5}$")
        self.assertIn(value.strip(), bytes(first.needle).decode())

    def testValueIsNotInTheQuery(self):
        case = self.script.makeCase(self.encoder, self.script.EVAL_TEMPLATES["rust"], "rust", 0)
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

    def testEncoderReadsTheTokenizerOfATrimmedCheckpoint(self):
        import tempfile

        from hoardwyrm.encoding import Encoder, tokenizerFor
        from hoardwyrm.vocab import saveTokenizer, trimTokenizer

        full = Encoder("python")
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "python.pt"
            self.assertIsNone(tokenizerFor(checkpoint, {}))
            with self.assertRaises(SystemExit):
                tokenizerFor(checkpoint, {"vocab": self.kept})
            saveTokenizer(trimTokenizer(self.spec, self.kept), checkpoint.with_suffix(".tokenizer.json"))
            small = Encoder("python", tokenizerFor(checkpoint, {"vocab": self.kept}))
            with self.assertRaises(SystemExit):
                Encoder("rust", tokenizerFor(checkpoint, {"vocab": self.kept}))
        self.assertEqual(small.encode(SAMPLE), [self.kept.index(index) for index in full.encode(SAMPLE)])
        self.assertEqual(small.tag, self.kept.index(full.tag))
        self.assertEqual(small.module.SPECIAL["eos"], self.kept.index(full.module.SPECIAL["eos"]))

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


class DecodeTest(unittest.TestCase):
    """The cached decoder must give the logits of a full pass, also after the sliding-window layers' ring has wrapped."""

    def model(self, **options):
        torch.manual_seed(1)
        model = Model(ModelConfig(**{**PRESETS["tiny"], "window": 128, "globalEvery": 2, "checkpointing": False, **options})).eval()
        for name, weight in model.named_parameters():
            if name.endswith(("qUp.weight", "oUp.weight")):
                torch.nn.init.normal_(weight, std=0.05)  # adapters start as zeros: make them matter
        return model

    def cachedLogits(self, model, ids, promptLength):
        from hoardwyrm.decode import KvCache, paddedLength, prefill, prefillMasks, step
        from hoardwyrm.model import buildRope

        device = torch.device("cpu")
        cache = KvCache(model.cfg, len(ids), device)
        rope = buildRope(max(len(ids), paddedLength(promptLength)), model.cfg.headDim, model.cfg.ropeBase, device)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            logits = [prefill(model, cache, ids[:promptLength], prefillMasks(paddedLength(promptLength), model.cfg.window, device), rope)]
            logits += [step(model, cache, ids[position], position, rope) for position in range(promptLength, len(ids) - 1)]
        return torch.stack(logits)

    def fullLogits(self, model, ids, promptLength):
        from hoardwyrm.model import buildMasks

        padded = -(-len(ids) // 128) * 128
        buffer = torch.tensor([ids + [0] * (padded - len(ids))])
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            hidden = model.encode(buffer, buildMasks(padded, model.cfg.window, torch.device("cpu")))
            return torch.nn.functional.linear(hidden[0, promptLength - 1 : len(ids) - 1], model.embed.weight).float()

    def check(self, model):
        torch.manual_seed(2)
        ids = torch.randint(0, model.cfg.vocabSize, (420,)).tolist()  # window 128: the ring wraps twice
        cached, full = self.cachedLogits(model, ids, 200), self.fullLogits(model, ids, 200)
        self.assertEqual(cached.shape, full.shape)
        self.assertLess((cached - full).abs().max().item(), 0.05)
        self.assertGreater(full.std().item(), 0.0)

    def testCachedLogitsMatchAFullPassOnADenseModel(self):
        self.check(self.model())

    def testCachedLogitsMatchWithAnExpertAndAdapters(self):
        self.check(self.model(nExperts=2, residentExperts=1, expertFfn=64, adapterRank=4))

    def testChunkedPromptPassMatchesTheWholePromptPassAndLeavesTheSameCache(self):
        from hoardwyrm.decode import KvCache, paddedLength, prefill, prefillChunked, prefillMasks, step
        from hoardwyrm.model import buildRope

        model = self.model(nExperts=2, residentExperts=1, expertFfn=64, adapterRank=4)
        torch.manual_seed(3)
        ids = torch.randint(0, model.cfg.vocabSize, (600,)).tolist()
        prompt, chunk, device = ids[:500], 256, torch.device("cpu")  # window 128: the ring wraps within a chunk
        wholeCache, chunkedCache = KvCache(model.cfg, 1024, device), KvCache(model.cfg, 600, device)
        wholeRope = buildRope(1024, model.cfg.headDim, model.cfg.ropeBase, device)
        chunkedRope = buildRope(max(600, paddedLength(500, chunk)), model.cfg.headDim, model.cfg.ropeBase, device)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            whole = [prefill(model, wholeCache, prompt, prefillMasks(1024, model.cfg.window, device), wholeRope)]
            chunked = [prefillChunked(model, chunkedCache, prompt, chunk, chunkedRope)]
            whole += [step(model, wholeCache, ids[p], p, wholeRope) for p in range(500, 530)]
            chunked += [step(model, chunkedCache, ids[p], p, chunkedRope) for p in range(500, 530)]
        self.assertLess((torch.stack(whole) - torch.stack(chunked)).abs().max().item(), 0.05)
        self.assertGreater(torch.stack(whole).std().item(), 0.0)

    def testGenerateRunsALongPromptInChunks(self):
        from hoardwyrm.decode import generate

        model = self.model()
        prompt = torch.randint(0, model.cfg.vocabSize, (700,)).tolist()
        self.assertEqual(len(generate(model, prompt, 760, 20, lambda new: False, chunk=256)), 20)  # exact agreement with chunk=0 is not asserted: bf16 near-ties can flip a token

    def testCacheSizesAreAWindowForSlidingLayersAndEverythingForGlobalOnes(self):
        from hoardwyrm.decode import KvCache

        cache = KvCache(self.model().cfg, 1000, torch.device("cpu"))
        self.assertEqual(cache.sizes, [128, 1000, 128, 1000])
        self.assertEqual(KvCache(self.model().cfg, 100, torch.device("cpu")).sizes, [100] * 4)

    def testGenerateStopsAtMaxNewAtTheLengthAndWhenDone(self):
        from hoardwyrm.decode import generate

        model = self.model()
        prompt = list(range(5, 25))
        self.assertEqual(len(generate(model, prompt, 1024, 7, lambda new: False)), 7)
        self.assertEqual(len(generate(model, prompt, 25, 50, lambda new: False)), 5)
        self.assertEqual(len(generate(model, prompt, 1024, 50, lambda new: len(new) == 3)), 3)
        self.assertEqual(generate(model, prompt, 1024, 6, lambda new: False), generate(model, prompt, 1024, 6, lambda new: False))


class ReasoningEvalTest(unittest.TestCase):
    def testOutputAnswersAreWhatTheFunctionsReturn(self):
        module = loadScript("eval-reasoning")
        for kind in module.KINDS:
            for task in module.outputTasks(kind, 30):
                scope: dict = {}
                exec(f"def f(x):\n{task.body}", scope)  # our own templates, not model output
                self.assertEqual(str(scope["f"](task.argument)), task.answer, f"{kind}: {task}")

    def testOutputTasksAreTheSameOnEveryRun(self):
        module = loadScript("eval-reasoning")
        self.assertEqual(module.outputTasks("loop", 5), module.outputTasks("loop", 5))

    def testBugTaskDiffersInOneOperatorOfTheLine(self):
        module = loadScript("eval-reasoning")
        content = "".join(f"v{n} = {n}\n" for n in range(6)) + "if v1 == v2:\n    v3 = 0\n"
        task = module.fileBugTask("a.py", content, "python", module.random.Random(0))
        self.assertTrue(task.right.startswith("\nif v1 == v2:\n"))
        self.assertEqual(task.wrong, task.right.replace(" == ", " != "))
        self.assertEqual(task.before + task.right, content)

    def testAFileWithNothingToSwapGivesNoBugTask(self):
        module = loadScript("eval-reasoning")
        self.assertIsNone(module.fileBugTask("a.py", "x = 1\n" * 20, "python", module.random.Random(0)))


class QualityTest(unittest.TestCase):
    """Model-rated quality (scripts/hoardwyrm/quality.py) on synthetic shards where token range 100-199 is "good" and 300-399 "junk"."""

    VOCAB = 512

    def writeShard(self, directory: Path, ranges: list[tuple[int, int]], docs: list[bool] | None = None) -> Path:
        import numpy as np

        rng = np.random.default_rng(0)
        documents = [rng.integers(low, high, 3000) for low, high in ranges]
        path = directory / "train-pack-00000.bin"
        np.concatenate(documents).astype(np.uint16).tofile(path)
        np.save(path.with_suffix(".idx.npy"), np.concatenate([[0], np.cumsum([len(d) for d in documents])]))
        np.save(path.with_suffix(".docs.npy"), np.array(docs or [False] * len(ranges)))
        return path

    def planted(self, count: int = 300):
        import numpy as np

        rng = np.random.default_rng(1)
        good = rng.integers(100, 200, (count, 1024))
        junk = rng.integers(300, 400, (count, 1024))
        return np.concatenate([good, junk]), np.array([5.0] * count + [1.0] * count)

    def testRatingsAreParsedStrictly(self):
        from hoardwyrm.quality import parseRating

        self.assertEqual([parseRating(text) for text in ("4", " 5.\n", "3 out of 5", "6", "", "ok 4")], [4, 5, None, None, None, None])

    def testClassifierRecoversAPlantedSignal(self):
        import numpy as np

        from hoardwyrm.quality import evaluate, fitClassifier, saveClassifier, loadClassifier, windowScore

        windows, ratings = self.planted()
        held = np.arange(len(ratings)) % 5 == 0
        model = fitClassifier(windows[~held], ratings[~held], self.VOCAB, epochs=10)
        result = evaluate(model, windows[held], ratings[held])
        self.assertGreater(result["pearson"], 0.95)
        self.assertGreater(result["aucGood"], 0.99)
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            saveClassifier(model, Path(directory) / "c.npz", {})
            again = loadClassifier(Path(directory) / "c.npz")
        self.assertEqual(windowScore(model, windows[0]), windowScore(again, windows[0]))

    def testShardScoresFollowTheDocumentsAndKeepTheirOrder(self):
        import tempfile

        import numpy as np

        from hoardwyrm.quality import fitClassifier, scoreShard, windowStarts

        windows, ratings = self.planted()
        model = fitClassifier(windows, ratings, self.VOCAB, epochs=10)
        with tempfile.TemporaryDirectory() as directory:
            path = self.writeShard(Path(directory), [(100, 200), (300, 400), (100, 200)])
            scores = scoreShard(model, path)
        self.assertEqual(scores.dtype, np.float16)
        self.assertEqual(len(scores), 3)
        self.assertGreater(float(scores[0]), float(scores[1]) + 0.5)
        self.assertGreater(float(scores[2]), float(scores[1]) + 0.5)
        self.assertEqual(windowStarts(500), [0])
        self.assertEqual(len(windowStarts(100000)), 8)
        self.assertEqual(windowStarts(100000)[-1], 100000 - 1024)

    def testSamplingSkipsControlTokensAndDocsDocuments(self):
        import tempfile

        import numpy as np

        from hoardwyrm.quality import WINDOW, sampleLanguage

        with tempfile.TemporaryDirectory() as directory:
            language = Path(directory) / "go"
            language.mkdir()
            path = self.writeShard(language, [(100, 200), (300, 400), (500, 510)], [False, False, True])
            tokens = np.memmap(path, dtype=np.uint16, mode="r+")
            tokens[100:104] = 7  # control tokens inside the first document
            tokens.flush()
            rows = sampleLanguage(language, 40, np.array([7]), seed=0)
            again = sampleLanguage(language, 40, np.array([7]), seed=0)
        self.assertEqual(len(rows), 40)
        self.assertEqual([row["id"] for row in rows], [row["id"] for row in again])
        self.assertTrue(all(len(row["tokens"]) == WINDOW and 7 not in row["tokens"] for row in rows))
        self.assertTrue(all(max(row["tokens"]) < 500 for row in rows), "documents from data-docs.py are not sampled")

    def testRaterClientHandlesAnswersAndFailures(self):
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        from hoardwyrm.quality import isLocal, rate

        answers = iter(["4", "great code", "2"])
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                body = json.dumps({"choices": [{"message": {"content": next(answers)}}]}).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        results = [rate(url, "m", "x = 1", 16, 5) for _ in range(3)]
        server.shutdown()
        server.server_close()
        self.assertEqual(results, [(True, 4), (True, None), (True, 2)])
        self.assertEqual(seen[0]["temperature"], 0)
        self.assertEqual(seen[0]["messages"][1]["content"], "x = 1")
        self.assertEqual(rate(url, "m", "x", 16, 1), (False, None))
        self.assertTrue(isLocal(url))
        self.assertFalse(isLocal("https://api.example.com/v1/chat/completions"))

    def testSummaryComparesStarredRepositoriesWithTheRest(self):
        import tempfile

        import numpy as np

        from hoardwyrm.loader import SIGNALS
        from hoardwyrm.quality import summarize

        with tempfile.TemporaryDirectory() as directory:
            path = self.writeShard(Path(directory), [(100, 200), (300, 400)])
            np.save(path.with_suffix(".quality.npy"), np.array([0.9, 0.2], dtype=np.float16))
            signals = np.zeros(2, dtype=SIGNALS)
            signals["stars"], signals["tests"] = [50, 0], [True, False]
            np.save(path.with_suffix(".signals.npy"), signals)
            result = summarize(Path(directory))
        self.assertAlmostEqual(result["meanStarredWithTests"], 0.9, places=2)
        self.assertAlmostEqual(result["meanOthers"], 0.2, places=2)
        self.assertEqual(result["documents"], 2)


class BundleTest(unittest.TestCase):
    """The export bundle (hoardwyrm/bundle.py) and the completion prompts (hoardwyrm/completion.py)."""

    def model(self, **options):
        torch.manual_seed(3)
        return Model(ModelConfig(**{**PRESETS["tiny"], "checkpointing": False, **options})).eval()

    def checkpoint(self, mixture: bool = False) -> dict:
        from hoardwyrm.experts import coreState, expertState

        model = self.model(**({"nExperts": 2, "residentExperts": 1, "expertFfn": 64} if mixture else {}))
        saved = {"config": asdict(model.cfg), "step": 5, "model": coreState(model) if mixture else model.state_dict()}
        if not mixture:
            return saved
        first = expertState(model)
        return {**saved, "experts": {0: first, 1: {name: value + 0.5 for name, value in first.items()}}, "expertByLanguage": {"python": 0, "go": 1, "rust": 1}}

    def tokenizerJson(self) -> str:
        return (SCRIPTS.parent / "tokenizer" / "tokenizer.json").read_text()

    def logits(self, model, ids):
        from hoardwyrm.model import buildMasks

        buffer = torch.tensor([ids + [0] * (128 - len(ids))])
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            hidden = model.encode(buffer, buildMasks(128, model.cfg.window, torch.device("cpu")))
            return F.linear(hidden[0, : len(ids)], model.embed.weight).float()

    def export(self, saved, directory, languages, dtype=torch.float32):
        from hoardwyrm.bundle import exportBundle

        path = Path(directory) / "x.safetensors"
        exportBundle(saved, languages, self.tokenizerJson(), "test/step-5.pt", path, dtype)
        return path

    def testTensorsAndMetadataSurviveAWriteAndRead(self):
        import tempfile

        from hoardwyrm.bundle import readBundle, writeBundle

        tensors = {"a.b": torch.randn(3, 4).bfloat16(), "c": torch.arange(5), "d": torch.randn(2, 2), "empty": torch.empty(0, 3)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t.safetensors"
            writeBundle(path, tensors, {"note": "hi"})
            read, meta = readBundle(path, verify=True)
            self.assertEqual(path.stat().st_size % 8, 0)
        self.assertEqual(meta["note"], "hi")
        self.assertEqual(sorted(read), sorted(tensors))
        self.assertTrue(all(read[name].dtype == tensors[name].dtype and torch.equal(read[name], tensors[name]) for name in tensors))

    def testDamagedFilesAreRefused(self):
        import tempfile

        from hoardwyrm.bundle import readBundle, writeBundle

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t.safetensors"
            writeBundle(path, {"w": torch.arange(100.0)}, {})
            raw = path.read_bytes()
            for name, damaged in {
                "short": raw[:-10],
                "garbage header size": (10**12).to_bytes(8, "little") + raw[8:],
                "not ours": (2).to_bytes(8, "little") + b"{}",
            }.items():
                path.write_bytes(damaged)
                with self.assertRaises(ValueError, msg=name):
                    readBundle(path)
            path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
            readBundle(path)  # a flipped bit is not a structural error...
            with self.assertRaises(ValueError):
                readBundle(path, verify=True)  # ...but the checksum catches it

    def testADenseExportReproducesTheModel(self):
        import tempfile

        from hoardwyrm.bundle import loadBundle

        saved = self.checkpoint()
        model = self.model()
        model.load_state_dict(saved["model"])
        ids = list(range(10, 90))
        with tempfile.TemporaryDirectory() as directory:
            exact = loadBundle(self.export(saved, directory, ["python"]), verify=True)
            half = loadBundle(self.export(saved, directory, ["python"], torch.bfloat16), verify=True)
        want = self.logits(model, ids)
        self.assertEqual(exact.languages, ["python"])
        self.assertEqual(exact.specials["tags"]["python"], Encoder("python").tag)
        self.assertEqual((self.logits(exact.model.eval(), ids) - want).abs().max().item(), 0.0)
        self.assertLess((self.logits(half.model.eval(), ids) - want).abs().max().item(), 0.05)

    def testAMixtureBundleHoldsOneExpertAndItsLanguages(self):
        import tempfile

        from hoardwyrm.bundle import loadBundle, readBundle

        saved = self.checkpoint(mixture=True)
        with tempfile.TemporaryDirectory() as directory:
            path = self.export(saved, directory, ["rust"])
            bundle = loadBundle(path)
            tensors, _ = readBundle(path)
            with self.assertRaises(ValueError):
                self.export(saved, directory, ["python", "go"])
            with self.assertRaises(ValueError):
                self.export(saved, directory, [])
            with self.assertRaises(ValueError):
                self.export(saved, directory, ["java"])
        self.assertEqual(bundle.languages, ["go", "rust"])
        expertNames = [name for name in tensors if ".experts." in name]
        self.assertTrue(expertNames)
        self.assertTrue(all(torch.equal(tensors[name], saved["experts"][1][name]) for name in expertNames))
        self.assertFalse(any(name.startswith("mtp.") for name in tensors))

    def testATrimmedCheckpointKeepsItsVocabulary(self):
        import json
        import tempfile

        from hoardwyrm.bundle import readBundle

        saved = {**self.checkpoint(), "vocab": list(range(32768)), "fullVocabSize": 32768}
        with tempfile.TemporaryDirectory() as directory:
            _, meta = readBundle(self.export(saved, directory, ["go"]))
        self.assertEqual(json.loads(meta["vocab"]), list(range(32768)))
        self.assertEqual(meta["fullVocabSize"], "32768")
        self.assertEqual(meta["step"], "5")

    def testPromptsFollowTheTrainingFormat(self):
        from hoardwyrm.completion import Source, buildPrompt, fitContext

        encoder = Encoder("python")
        special = encoder.module.SPECIAL
        plain = buildPrompt(encoder, [], "a.py", "x = 1\n", None, 100)
        self.assertEqual(plain, [encoder.tag, *encoder.header("a.py"), *encoder.encode("x = 1\n")])
        fim = buildPrompt(encoder, [], "a.py", "x = ", "\nprint(x)\n", 100)
        self.assertEqual(fim[-1], special["fimMiddle"])
        self.assertEqual(fim.index(special["fimPrefix"]), 1 + len(encoder.header("a.py")))
        withContext = buildPrompt(encoder, [Source("b.py", "y = 2\n")], "a.py", "x = ", None, 100)
        self.assertEqual(withContext[: 1 + len(encoder.header("b.py"))], [encoder.tag, *encoder.header("b.py")])
        self.assertEqual(fitContext([[1, 2, 3], [4, 5]], 4), [2, 3, 4, 5])
        self.assertEqual(fitContext([[1, 2, 3], [4, 5]], 0), [])
        tight = len(plain)
        self.assertEqual(buildPrompt(encoder, [Source("b.py", "y = 2\n" * 50)], "a.py", "x = 1\n", None, tight), plain)
        with self.assertRaises(ValueError):
            buildPrompt(encoder, [], "a.py", "x = 1\n", None, tight - 1)


class ChunkedTest(unittest.TestCase):
    def test_chunks_match_one_pass_with_and_without_gradients(self):
        from hoardwyrm.model import chunked

        x = torch.randn(1, 10, 4, requires_grad=True)
        fn = lambda h: h * 2 + 1
        with torch.no_grad():
            self.assertTrue(torch.equal(chunked(fn, x, 3), fn(x)))
        self.assertTrue(torch.equal(chunked(fn, x, 3), fn(x)))


class CoreStreamingTest(unittest.TestCase):
    """--stream-core of memory-probe.py (hoardwyrm/quant.py): which layers are streamed, when they move, and that OffloadedCheckpoint holds them for the backward."""

    def buildFrozen(self):
        from hoardwyrm.quant import buildCoreModel

        cfg = replace(ModelConfig(**PRESETS["tiny"]), freezeCore=True, nExperts=2, residentExperts=1)
        model, _ = buildCoreModel(cfg, torch.device("cpu"), "bf16", 0)
        loadScript("memory-probe").freezeCore(model)
        return model

    def test_only_frozen_core_layers_are_streamed_never_experts(self):
        from hoardwyrm.quant import isStreamed

        model = self.buildFrozen()
        with mock.patch("hoardwyrm.quant.STREAM_MIN_PARAMS", 1000):  # the tiny model's norms (32 or 128 weights) stay out, its linears (16k and more) go in
            streamed = {name for name, module in model.blocks[0].named_modules() if isStreamed(name, module)}
        self.assertEqual(streamed, {"attn.q", "attn.kv", "attn.o", "mlp.gateUp", "mlp.down"})  # the experts train, so they are out by requires_grad as well as by name
        model.blocks[0].attn.q.weight.requires_grad = True
        with mock.patch("hoardwyrm.quant.STREAM_MIN_PARAMS", 1000):
            self.assertFalse(isStreamed("attn.q", model.blocks[0].attn.q))  # a trainable layer is never streamed

    def test_streamed_layers_come_in_for_the_block_and_go_out_in_order(self):
        from hoardwyrm.quant import CoreStreamer

        class Stub(torch.nn.Module):
            def __init__(self, log: list, name: str):
                super().__init__()
                self.log, self.label = log, name

            def to(self, device, *args, **kwargs):
                self.log.append((self.label, str(device)))
                return self

        log: list = []
        streamer = CoreStreamer(torch.nn.Module(), torch.device("cpu"))
        streamer.modules = [Stub(log, "a"), Stub(log, "b")]
        with streamer.resident():
            log.append(("run", ""))
        with self.assertRaises(RuntimeError), streamer.resident():
            raise RuntimeError  # the weights go back out even when the block fails
        self.assertEqual(log, [("a", "cpu"), ("b", "cpu"), ("run", ""), ("a", "cpu"), ("b", "cpu"), ("a", "cpu"), ("b", "cpu"), ("a", "cpu"), ("b", "cpu")])

    def test_streaming_wires_every_block_to_its_own_streamer(self):
        from hoardwyrm.quant import streamCore

        model = self.buildFrozen()
        self.assertTrue(all(block.coreResident is nullcontext for block in model.blocks))  # off unless asked for
        with mock.patch("hoardwyrm.quant.STREAM_MIN_PARAMS", 1000):
            count = streamCore(model, torch.device("cpu"))
        self.assertEqual(count, 5 * model.cfg.nLayers)
        self.assertEqual(len({id(block.coreResident.__self__) for block in model.blocks}), model.cfg.nLayers)

    @unittest.skipUnless(torch.cuda.is_available(), "OffloadedCheckpoint pins CPU memory, which needs CUDA")
    def test_offloaded_checkpoint_holds_the_layer_for_forward_and_backward(self):
        from hoardwyrm.model import OffloadedCheckpoint

        events: list[str] = []

        @contextmanager
        def hold():
            events.append("in")
            try:
                yield
            finally:
                events.append("out")

        weight = torch.randn(8, 8, device="cuda")
        x = torch.randn(4, 8, device="cuda", requires_grad=True)
        fn = lambda h: torch.tanh(h @ weight)
        OffloadedCheckpoint.apply(fn, x, hold).sum().backward()
        self.assertEqual(events, ["in", "out", "in", "out"])  # once for the forward, once for the recompute and gradient
        reference = x.detach().clone().requires_grad_(True)
        fn(reference).sum().backward()
        self.assertTrue(torch.allclose(x.grad, reference.grad))


class CoreStorageTest(unittest.TestCase):
    """The frozen-core options of memory-probe.py (hoardwyrm/quant.py); int8 and nf4 need bitsandbytes and a GPU, so only the layout is checked here."""

    def build(self, rank: int):
        from hoardwyrm.quant import buildCoreModel

        cfg = replace(ModelConfig(**PRESETS["tiny"]), freezeCore=True)
        return buildCoreModel(cfg, torch.device("cpu"), "bf16", rank)

    def test_lora_wraps_every_core_linear_and_only_it_trains(self):
        from hoardwyrm.quant import LoraLinear

        rank = 4
        model, logicalParams = self.build(rank)
        probe = loadScript("memory-probe")
        probe.freezeCore(model)
        wrapped = [m for m in model.modules() if isinstance(m, LoraLinear)]
        self.assertEqual(len(wrapped), 5 * model.cfg.nLayers)  # q, kv, o, gateUp, down
        trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        self.assertTrue(all(".lora" in name for name in trainable))
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), sum(rank * (m.loraDown.in_features + m.loraUp.out_features) for m in wrapped))
        self.assertGreater(logicalParams, 0)

    def test_lora_starts_as_identity(self):
        model, _ = self.build(4)
        x = torch.randn(2, 3, model.cfg.dModel, dtype=torch.bfloat16)
        layer = model.blocks[0].attn.q
        with torch.autocast("cpu", dtype=torch.bfloat16):  # as in training: fp32 adapters over a bf16 core
            self.assertTrue(torch.equal(layer(x), layer.base(x)))

    def test_converting_a_loaded_model_changes_only_the_core_linears(self):
        from hoardwyrm.model import buildMasks
        from hoardwyrm.quant import convertLoadedModel

        torch.manual_seed(0)
        cfg = replace(ModelConfig(**PRESETS["tiny"]), checkpointing=False, nExperts=2, residentExperts=1)
        model = Model(cfg).eval()
        ids = torch.randint(0, cfg.vocabSize, (1, 128))
        masks = buildMasks(128, cfg.window, torch.device("cpu"))
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            before = model.encode(ids, masks).float()
        convertLoadedModel(model, "bf16", torch.device("cpu"))
        block = model.blocks[0]
        self.assertEqual({block.attn.q.weight.dtype, block.attn.o.weight.dtype, block.mlp.down.weight.dtype}, {torch.bfloat16})
        self.assertEqual(model.embed.weight.dtype, torch.float32)  # the embedding keeps its dtype
        self.assertEqual(block.experts[0].down.weight.dtype, torch.float32)  # so do the experts
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            after = model.encode(ids, masks).float()
        self.assertLess((before - after).abs().max().item(), 0.05)  # bf16 storage barely moves the output

    def test_fp32_storage_changes_nothing_but_the_device(self):
        from hoardwyrm.quant import convertLoadedModel

        model = Model(replace(ModelConfig(**PRESETS["tiny"]), checkpointing=False))
        before = {name: (p.dtype, p.detach().clone()) for name, p in model.named_parameters()}
        convertLoadedModel(model, "fp32", torch.device("cpu"))
        self.assertTrue(all(p.dtype == before[name][0] and torch.equal(p, before[name][1]) for name, p in model.named_parameters()))

    def test_without_lora_the_core_is_unchanged_and_bf16(self):
        model, logicalParams = self.build(0)
        self.assertEqual(logicalParams, sum(p.numel() for p in model.parameters()))
        self.assertEqual(model.blocks[0].attn.q.weight.dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
