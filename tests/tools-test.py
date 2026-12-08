"""CPU checks for the eval and checkpoint tools: python tests/tools-test.py"""

import argparse
import importlib.util
import sys
import unittest
from pathlib import Path

import torch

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


if __name__ == "__main__":
    unittest.main()
