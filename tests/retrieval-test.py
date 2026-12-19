"""Checks for the retrieval exercises with a character-level stand-in for the tokenizer: python tests/retrieval-test.py"""

import re
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from hoardwyrm.retrieval import EVAL_TEMPLATES, TRAINING_TEMPLATES, plant, windowPlanter

LANGUAGES = sorted(EVAL_TEMPLATES)


class CharacterEncoder:
    """One token per character, so a planted window reads back as text."""

    def __init__(self, language: str = "python"):
        self.language = language

    def encode(self, text: str) -> list[int]:
        return [ord(character) for character in text]

    def header(self, path: str) -> list[int]:
        return self.encode(f"\n### file: {path}\n")


def window(files: int, size: int = 8001) -> np.ndarray:
    text = "".join(f"\n### file: f{number}.py\n" + "~" * (size // files) for number in range(files))
    return np.array([1, *CharacterEncoder().encode(text)][:size], dtype=np.int64)


def planted(tokens: np.ndarray, language: str = "python", seed: int = 0) -> str:
    result = plant(tokens, CharacterEncoder(), TRAINING_TEMPLATES[language], np.random.default_rng(seed))
    return "".join(map(chr, result))


class RetrievalTest(unittest.TestCase):
    def testLengthStaysAndEveryNameIsDefinedBeforeItIsUsed(self):
        for language in LANGUAGES:
            for files in (1, 20):
                text = planted(window(files), language)
                self.assertEqual(len(text), 8001)
                names = re.findall(r"(?:MAX|MIN|DEFAULT|TOTAL|BASE|PORT|SIZE)_[A-Z]{5}", text)
                self.assertEqual(len(set(names)), 8)
                for name in set(names):
                    first, last = text.index(name), text.rindex(name)
                    self.assertLess(first, last)
                    defined = re.compile(r"\d{5}").search(text, first).group()
                    self.assertEqual(re.compile(r"\d{5}").search(text, last).group(), defined)

    def testExercisesGoBetweenFilesNotInside(self):
        text = planted(window(20))
        self.assertTrue(all(len(run) == 8001 // 20 for run in re.findall(r"~+", text)[:-1]))

    def testSameDrawSameWindow(self):
        self.assertEqual(planted(window(20), seed=3), planted(window(20), seed=3))
        self.assertNotEqual(planted(window(20), seed=3), planted(window(20), seed=4))

    def testShortWindowIsLeftAlone(self):
        tokens = window(1, 200)
        np.testing.assert_array_equal(plant(tokens, CharacterEncoder(), TRAINING_TEMPLATES["go"], np.random.default_rng(0)), tokens)

    def testTrainingWordingIsNeverTheEvalWording(self):
        self.assertEqual(sorted(TRAINING_TEMPLATES), LANGUAGES)
        for language in LANGUAGES:
            held = EVAL_TEMPLATES[language]
            self.assertNotIn(held.query, [template.query for template in TRAINING_TEMPLATES[language]])
            self.assertNotIn(held.needlePath, [template.needlePath for template in TRAINING_TEMPLATES[language]])

    def testPlanterMakesOneEncoderPerLanguage(self):
        made: list[str] = []
        plantWindow = windowPlanter(lambda language: made.append(language) or CharacterEncoder(language))
        for language in ("go", "rust", "go"):
            plantWindow(window(20), language, np.random.default_rng(0))
        self.assertEqual(made, ["go", "rust"])


if __name__ == "__main__":
    unittest.main()
