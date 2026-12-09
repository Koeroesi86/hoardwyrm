"""Prompts for completing code with a bundle, in the document format the model was trained on (scripts/data-tokenize.py):

    <|lang:NAME|> \\n### file: path\\n<content> \\n### file: path2\\n<content> ...

Files given as context come first (earliest dropped first when the prompt does not fit), then the file being written. Plain
completion continues the file after the prefix; fill-in-the-middle puts the text after the cursor in front of the middle marker.
"""

from dataclasses import dataclass

from hoardwyrm.encoding import Encoder


@dataclass(frozen=True)
class Source:
    path: str
    text: str


def contextTokens(encoder: Encoder, files: list[Source]) -> list[list[int]]:
    """One token list per context file: its header, then its text."""
    return [[*encoder.header(file.path), *encoder.encode(file.text)] for file in files]


def fitContext(pieces: list[list[int]], room: int) -> list[int]:
    """The newest files that fit in room tokens; a file that does not fit whole is cut from its start, so its end is kept."""
    kept: list[list[int]] = []
    for piece in reversed(pieces):
        left = room - sum(len(item) for item in kept)
        if left <= 0:
            break
        kept.append(piece[len(piece) - left :] if len(piece) > left else piece)
    return [token for piece in reversed(kept) for token in piece]


def buildPrompt(encoder: Encoder, context: list[Source], target: str, prefix: str, suffix: str | None, budget: int) -> list[int]:
    """Tag, context files, the target's header and prefix (and the suffix and markers for fill-in-the-middle), at most `budget` tokens.
    The prefix and suffix are never cut: a prompt that cannot hold them raises ValueError."""
    special = encoder.module.SPECIAL
    header = encoder.header(target)
    before = encoder.encode(prefix)
    after = encoder.encode(suffix) if suffix is not None else None
    if after is None:
        fixed = [*header, *before]
    else:
        fixed = [*header, special["fimPrefix"], *before, special["fimSuffix"], *after, special["fimMiddle"]]
    room = budget - 1 - len(fixed)
    if room < 0:
        raise ValueError(f"the file around the cursor needs {len(fixed) + 1} tokens but the budget is {budget}")
    return [encoder.tag, *fitContext(contextTokens(encoder, context), room), *fixed]
