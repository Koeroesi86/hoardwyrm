"""Benchmark tasks as text, shared by data-filter.py (line matching) and contamination-check.py (13-gram matching).

The tasks are only used to find copies in the training data; they are not redistributed and never trained on.
"""

import re
from collections import Counter
from collections.abc import Iterator
from fnmatch import fnmatch
from itertools import islice

# (source name, dataset repo, file patterns)
BENCHMARK_SOURCES = [
    ("humaneval", "openai/openai_humaneval", ["openai_humaneval/*.parquet"]),
    ("mbpp", "google-research-datasets/mbpp", ["full/*.parquet"]),
    ("humaneval-plus", "evalplus/humanevalplus", ["data/*.parquet"]),
    ("mbpp-plus", "evalplus/mbppplus", ["data/*.parquet"]),
    ("bigcodebench", "bigcode/bigcodebench", ["data/v0.1.4-*.parquet"]),
    *(
        (f"multipl-e-{kind}-{lang}", "nuprl/MultiPL-E", [f"{kind}-{lang}/*.parquet"])
        for kind in ("humaneval", "mbpp")
        for lang in ("ts", "rs", "go")
    ),
]
NGRAM_WORDS = 13
MAX_ITEMS_PER_GRAM = 12  # a gram shared by more tasks is harness boilerplate
MIN_TEXT_WORDS = 3  # a gram with fewer words of two or more letters is a data literal (number or letter list)
TEXT_WORD = re.compile(r"[a-z]{2}")


def fetchRows(repo: str, patterns: list[str]) -> tuple[list[dict], int]:
    """All rows of the dataset files that match the patterns, and the number of files."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    names = [name for name in HfApi().list_repo_files(repo, repo_type="dataset") if any(fnmatch(name, pattern) for pattern in patterns)]
    return [row for name in names for row in pq.read_table(hf_hub_download(repo, name, repo_type="dataset")).to_pylist()], len(names)


def textFields(record: dict) -> dict[str, str]:
    """The text of one benchmark row by column: strings and lists of strings, whatever the column names are."""
    values = {name: [value] if isinstance(value, str) else value if isinstance(value, list) else [] for name, value in record.items()}
    return {name: "\n".join(part for part in parts if isinstance(part, str)) for name, parts in values.items()}


def ngrams(text: str) -> Iterator[tuple[str, ...]]:
    """Every run of NGRAM_WORDS words, lower-cased and split on whitespace, so reindented copies still match."""
    words = text.lower().split()
    return zip(*(islice(words, start, None) for start in range(NGRAM_WORDS)))


def carriesText(gram: tuple[str, ...]) -> bool:
    return sum(bool(TEXT_WORD.search(word)) for word in gram) >= MIN_TEXT_WORDS


class NgramIndex:
    """Finds the benchmark tasks that share NGRAM_WORDS consecutive words with a text.

    Grams do not cross columns. Ignored: grams found in more than MAX_ITEMS_PER_GRAM tasks, and data literals (see carriesText). A
    task with no gram left cannot be found; `unchecked` names those.
    """

    def __init__(self, items: list[dict]) -> None:
        """items: {"id": "<source>:<task>", "fields": {column: text}}."""
        grams = [{gram for text in item["fields"].values() for gram in ngrams(text)} for item in items]
        spread = Counter(gram for own in grams for gram in own)
        grams = [{gram for gram in own if spread[gram] <= MAX_ITEMS_PER_GRAM and carriesText(gram)} for own in grams]
        self.names = [item["id"] for item in items]
        self.sizes = [len(own) for own in grams]
        self.unchecked = [name for name, size in zip(self.names, self.sizes) if not size]
        self.gramToItems: dict[tuple[str, ...], list[int]] = {}
        for index, gram in ((index, gram) for index, own in enumerate(grams) for gram in own):
            self.gramToItems.setdefault(gram, []).append(index)

    def matches(self, content: str) -> list[tuple[str, int, int, str]]:
        """(task, shared grams, task grams, one shared gram) for every task found in content, largest share first."""
        if self.gramToItems.keys().isdisjoint(ngrams(content)):
            return []
        found = self.gramToItems.keys() & set(ngrams(content))
        shared = Counter(index for gram in found for index in self.gramToItems[gram])
        samples = {index: " ".join(gram) for gram in sorted(found, reverse=True) for index in self.gramToItems[gram]}
        return sorted(
            ((self.names[index], count, self.sizes[index], samples[index]) for index, count in shared.items()),
            key=lambda match: (-match[1] / match[2], match[0]),
        )
