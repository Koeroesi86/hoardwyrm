#!/usr/bin/env python3
"""Complete code with an exported bundle (scripts/export.py), on the GPU if there is one, with the KV-cache decoder.

  python scripts/complete.py --bundle exports/x.safetensors --file src/app.py --prefix-file src/app.py
  python scripts/complete.py --bundle exports/x.safetensors --file src/app.py --prefix-file before.txt --suffix-file after.txt
  python scripts/complete.py --bundle exports/x.safetensors --file src/app.py --prefix-file src/app.py --context src/util.py src/models.py

--prefix-file '-' reads the prefix from stdin. --suffix-file turns it into fill-in-the-middle. --context files go in front, in the
order given (put dependencies first); when the prompt does not fit --context-tokens, the earliest are cut. Prints only the completion.
"""

import argparse
import sys
from pathlib import Path

import torch

from hoardwyrm.bundle import loadBundle
from hoardwyrm.completion import Source, buildPrompt
from hoardwyrm.decode import generate
from hoardwyrm.encoding import Encoder


def readText(name: str) -> str:
    return sys.stdin.read() if name == "-" else Path(name).read_text()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--language", help="one of the bundle's languages (default: its first)")
    parser.add_argument("--file", required=True, help="path of the file being written, as it would appear in a repository")
    parser.add_argument("--prefix-file", required=True, dest="prefixFile")
    parser.add_argument("--suffix-file", dest="suffixFile")
    parser.add_argument("--context", nargs="*", default=[], type=Path)
    parser.add_argument("--context-tokens", type=int, default=8192, dest="contextTokens", help="prompt plus new tokens")
    parser.add_argument("--max-new", type=int, default=256, dest="maxNew")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stop-at-line", action="store_true", dest="stopAtLine", help="stop after the first line")
    args = parser.parse_args()
    bundle = loadBundle(args.bundle, verify=True)
    language = args.language or bundle.languages[0]
    if language not in bundle.languages:
        sys.exit(f"{args.bundle} serves {bundle.languages}, not {language}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle.model.to(device).eval()
    encoder = Encoder(language, tokenizerJson=bundle.tokenizerJson)
    context = [Source(str(path), path.read_text()) for path in args.context]
    suffix = readText(args.suffixFile) if args.suffixFile else None
    prompt = buildPrompt(encoder, context, args.file, readText(args.prefixFile), suffix, args.contextTokens - args.maxNew)
    eos = bundle.specials["eos"]
    stopAtLine = args.stopAtLine

    def isDone(new: list[int]) -> bool:
        return new[-1] == eos or (stopAtLine and "\n" in encoder.tokenizer.decode(new))

    generator = torch.Generator(device).manual_seed(args.seed)
    new = generate(bundle.model, prompt, args.contextTokens, args.maxNew, isDone, args.temperature, generator)
    text = encoder.tokenizer.decode([token for token in new if token != eos])
    print(text.split("\n")[0] if stopAtLine else text, end="")


if __name__ == "__main__":
    main()
