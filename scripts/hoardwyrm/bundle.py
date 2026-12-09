"""The export bundle: one file that holds everything needed to run one area of a model, and nothing used only in training.

The file is the safetensors layout (8-byte little-endian header length, a JSON header, then raw tensor bytes), so generic tools can
list and open its tensors, and reading it never runs code (no pickle). Our own fields are strings in the header's "__metadata__":

    format, version     "hoardwyrm-bundle", "1"
    config              ModelConfig as JSON (the resident expert is the only one in the file)
    languages           the languages this bundle serves (the ones that share its expert, or those given for a dense model)
    tokenizer           tokenizer.json of the bundle (the trimmed one for a trimmed checkpoint)
    specials            ids of the end marker and the fill-in-the-middle markers, and each language's tag
    vocab, fullVocabSize  only for a trimmed checkpoint: the old id of every row
    source, step        the checkpoint it came from
    dataSha256          SHA-256 of the tensor bytes, checked by readBundle(verify=True)

Not included: optimizer state, multi-token heads, the other experts. A mixture is exported once per area (hoardwyrm/plan.md design rule).
"""

import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import torch

from hoardwyrm.experts import isOptional
from hoardwyrm.model import Model, ModelConfig

FORMAT = "hoardwyrm-bundle"
VERSION = "1"
MAX_HEADER = 64 << 20  # a header larger than this is not ours
DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I64": torch.int64, "BOOL": torch.bool}
NAMES = {dtype: name for name, dtype in DTYPES.items()}
EXPORT_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}  # what floating-point weights are stored as
SPECIAL_TOKENS = {"eos": "<|endoftext|>", "fimPrefix": "<|fim_prefix|>", "fimMiddle": "<|fim_middle|>", "fimSuffix": "<|fim_suffix|>"}


def tensorBytes(tensor: torch.Tensor) -> bytes:
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def layout(tensors: dict[str, torch.Tensor]) -> tuple[dict, list[str]]:
    """The header entries (dtype, shape, byte offsets) and the tensor names in file order."""
    names = sorted(tensors)
    entries: dict[str, dict] = {}
    offset = 0
    for name in names:
        size = tensors[name].numel() * tensors[name].element_size()
        entries[name] = {"dtype": NAMES[tensors[name].dtype], "shape": list(tensors[name].shape), "data_offsets": [offset, offset + size]}
        offset += size
    return entries, names


def dataDigest(tensors: dict[str, torch.Tensor], names: list[str]) -> str:
    digest = hashlib.sha256()
    for name in names:
        digest.update(tensorBytes(tensors[name]))
    return digest.hexdigest()


def writeBundle(path: Path, tensors: dict[str, torch.Tensor], meta: dict[str, str]) -> str:
    """Write the file; returns the SHA-256 of its tensor bytes (also stored as dataSha256)."""
    entries, names = layout(tensors)
    sha = dataDigest(tensors, names)
    header = json.dumps({"__metadata__": {**meta, "format": FORMAT, "version": VERSION, "dataSha256": sha}, **entries}).encode()
    header += b" " * (-len(header) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as out:
        out.write(len(header).to_bytes(8, "little"))
        out.write(header)
        for name in names:
            out.write(tensorBytes(tensors[name]))
    return sha


def readHeader(path: Path) -> tuple[dict, int]:
    """The parsed header and the offset where the tensor bytes start; refuses anything that is not a bundle."""
    with path.open("rb") as file:
        size = int.from_bytes(file.read(8), "little")
        if not 0 < size <= MAX_HEADER or 8 + size > path.stat().st_size:
            raise ValueError(f"{path} is not a bundle: header length {size}")
        header = json.loads(file.read(size))
    meta = header.get("__metadata__", {})
    if meta.get("format") != FORMAT or meta.get("version") != VERSION:
        raise ValueError(f"{path} is not a {FORMAT} version {VERSION} file: {meta.get('format')} {meta.get('version')}")
    return header, 8 + size


def checkEntry(name: str, entry: dict, dataSize: int) -> int:
    """Validates one header entry against the file; returns its byte size."""
    if entry["dtype"] not in DTYPES:
        raise ValueError(f"tensor {name}: unknown dtype {entry['dtype']}")
    start, end = entry["data_offsets"]
    expected = math.prod(entry["shape"]) * torch.empty(0, dtype=DTYPES[entry["dtype"]]).element_size()
    if not 0 <= start <= end <= dataSize or end - start != expected:
        raise ValueError(f"tensor {name}: bytes {start}-{end} do not fit its shape {entry['shape']} in a file with {dataSize} data bytes")
    return end - start


def readBundle(path: Path, verify: bool = False) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    header, base = readHeader(path)
    meta = header.pop("__metadata__")
    dataSize = path.stat().st_size - base
    tensors: dict[str, torch.Tensor] = {}
    with path.open("rb") as file:
        for name, entry in header.items():
            size = checkEntry(name, entry, dataSize)
            file.seek(base + entry["data_offsets"][0])
            raw = bytearray(file.read(size))
            tensors[name] = torch.frombuffer(raw, dtype=DTYPES[entry["dtype"]]).reshape(entry["shape"]) if size else torch.empty(entry["shape"], dtype=DTYPES[entry["dtype"]])
    if verify and dataDigest(tensors, sorted(tensors)) != meta["dataSha256"]:
        raise ValueError(f"{path}: the tensor bytes do not match dataSha256")
    return tensors, meta


def servedLanguages(saved: dict, languages: list[str]) -> tuple[list[str], int | None]:
    """The languages a bundle serves and the expert index (None for a dense checkpoint). A mixture needs languages of one expert."""
    mapping = saved.get("expertByLanguage")
    if not saved.get("experts"):
        return languages, None
    unknown = [name for name in languages if name not in mapping]
    if unknown or not languages:
        raise ValueError(f"name languages of the mixture: {sorted(mapping)} (got {languages})")
    indices = {mapping[name] for name in languages}
    if len(indices) != 1:
        raise ValueError(f"{languages} use experts {sorted(indices)}: a bundle holds exactly one expert, export them separately")
    index = indices.pop()
    return sorted(name for name, value in mapping.items() if value == index), index


def exportTensors(saved: dict, expert: int | None, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Core plus the chosen expert, without training-only heads; floating-point weights stored as dtype."""
    state = {**saved["model"], **(saved["experts"][expert] if expert is not None else {})}
    return {name: value.to(dtype) if value.is_floating_point() else value for name, value in state.items() if not name.startswith("mtp.")}


def specialIds(tokenizerJson: str, languages: list[str]) -> dict:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_str(tokenizerJson)
    ids = {key: tokenizer.token_to_id(token) for key, token in SPECIAL_TOKENS.items()}
    tags = {name: tokenizer.token_to_id(f"<|lang:{name}|>") for name in languages}
    missing = [name for name, tag in tags.items() if tag is None]
    if missing or None in ids.values():
        raise ValueError(f"the tokenizer lacks the tags or markers for {missing or ids}")
    return {**ids, "tags": tags}


def bundleMeta(saved: dict, languages: list[str], tokenizerJson: str, source: str, config: ModelConfig) -> dict[str, str]:
    meta = {
        "config": json.dumps(asdict(config)),
        "languages": json.dumps(languages),
        "tokenizer": tokenizerJson,
        "specials": json.dumps(specialIds(tokenizerJson, languages)),
        "source": source,
        "step": str(saved.get("step", "")),
    }
    trimmed = {"vocab": json.dumps([int(i) for i in saved["vocab"]]), "fullVocabSize": str(saved["fullVocabSize"])} if "vocab" in saved else {}
    return {**meta, **trimmed}


def exportConfig(saved: dict) -> ModelConfig:
    """The model as it runs in the bundle: one resident expert, none of the training-only options."""
    return replace(ModelConfig(**saved["config"]), checkpointing=False, offloadActivations=False, compileBlocks=False, mtpHeads=0, freezeCore=False, freezeEmbeddings=False)


def exportBundle(saved: dict, languages: list[str], tokenizerJson: str, source: str, output: Path, dtype: torch.dtype = torch.bfloat16) -> str:
    """Write the bundle of the area `languages` belong to; returns the SHA-256 of its tensor bytes."""
    served, expert = servedLanguages(saved, languages)
    meta = bundleMeta(saved, served, tokenizerJson, source, exportConfig(saved))
    return writeBundle(output, exportTensors(saved, expert, dtype), meta)


class Bundle:
    """A bundle loaded for inference: the model, its tokenizer text, the served languages and the special ids."""

    def __init__(self, model: Model, meta: dict[str, str]):
        self.model = model
        self.meta = meta
        self.languages: list[str] = json.loads(meta["languages"])
        self.specials: dict = json.loads(meta["specials"])
        self.tokenizerJson = meta["tokenizer"]


def loadBundle(path: Path, verify: bool = False) -> Bundle:
    tensors, meta = readBundle(path, verify)
    model = Model(ModelConfig(**json.loads(meta["config"])))
    result = model.load_state_dict(tensors, strict=False)
    wrong = [*result.unexpected_keys, *(name for name in result.missing_keys if not isOptional(name))]
    if wrong:
        raise ValueError(f"{path}: the weights do not match the config: {wrong[:4]}")
    return Bundle(model, meta)
