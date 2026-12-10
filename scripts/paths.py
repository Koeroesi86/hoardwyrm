"""Where a data build reads and writes. HOARDWYRM_BUILD=v2 puts deduped/, packed/ and shards/ under data/v2/, so a new build
never touches the shards a running training job reads. Unset: directly under data/. data/filtered is shared by all builds.
An environment variable, not a flag, so that worker processes see it too."""

import os
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
BUILD = DATA / os.environ.get("HOARDWYRM_BUILD", "")
