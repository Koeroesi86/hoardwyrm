"""Text to token ids in the format the model was trained on (scripts/data-tokenize.py), for the evals."""

import importlib.util
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def tokenizeModule():
    """scripts/data-tokenize.py, for the document format the model was trained on."""
    spec = importlib.util.spec_from_file_location("dataTokenize", ROOT / "scripts" / "data-tokenize.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Encoder:
    def __init__(self, language: str):
        self.module = tokenizeModule()
        self.tokenizer = self.module.loadTokenizer()
        self.module.initSpecials()
        self.tag = self.tokenizer.token_to_id(f"<|lang:{language}|>")

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(self.module.sanitize(text, Counter()), add_special_tokens=False).ids

    def header(self, path: str) -> list[int]:
        """The marker that starts a file; the training text encodes it separately from the file's content."""
        return self.encode(f"\n### file: {path}\n")
