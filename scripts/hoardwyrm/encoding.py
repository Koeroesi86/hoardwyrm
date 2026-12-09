"""Text to token ids in the format the model was trained on (scripts/data-tokenize.py), for the evals."""

import importlib.util
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]


def tokenizeModule():
    """scripts/data-tokenize.py, for the document format the model was trained on."""
    spec = importlib.util.spec_from_file_location("dataTokenize", ROOT / "scripts" / "data-tokenize.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tokenizerFor(checkpoint: Path, saved: dict) -> Path | None:
    """The tokenizer written next to a trimmed checkpoint (scripts/vocab-trim.py); None for one with the full vocabulary."""
    if "vocab" not in saved:
        return None
    path = checkpoint.with_suffix(".tokenizer.json")
    if not path.exists():
        raise SystemExit(f"{checkpoint} is trimmed, so its tokenizer {path} is needed")
    return path


class Encoder:
    def __init__(self, language: str, tokenizerPath: Path | None = None, tokenizerJson: str | None = None):
        """tokenizerPath: the tokenizer of a trimmed checkpoint (tokenizerFor); tokenizerJson: the one inside a bundle.
        The ids they give are the checkpoint's own."""
        self.module = tokenizeModule()
        if tokenizerPath:
            self.module._tokenizer = Tokenizer.from_file(str(tokenizerPath))
        if tokenizerJson:
            self.module._tokenizer = Tokenizer.from_str(tokenizerJson)
        self.tokenizer = self.module.loadTokenizer()
        self.module.initSpecials()
        self.tag = self.tokenizer.token_to_id(f"<|lang:{language}|>")
        if self.tag is None:
            raise SystemExit(f"the tokenizer has no tag for {language}: a trimmed checkpoint serves only its own languages")

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(self.module.sanitize(text, Counter()), add_special_tokens=False).ids

    def header(self, path: str) -> list[int]:
        """The marker that starts a file; the training text encodes it separately from the file's content."""
        return self.encode(f"\n### file: {path}\n")


def splitValue(encoder: Encoder, before: str, after: str) -> tuple[list[int], list[int]] | None:
    """The tokens of `before` and of `after`, tokenized together as they would be in a file; None if the boundary merges a token."""
    first, whole = encoder.encode(before), encoder.encode(before + after)
    return (first, whole[len(first) :]) if whole[: len(first)] == first and len(whole) > len(first) else None
