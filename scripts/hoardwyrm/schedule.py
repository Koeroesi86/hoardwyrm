"""Training schedules: stages of context length and their token shares. No torch, so tools can read it."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    seqLen: int
    accumulate: int  # windows per optimizer step
    share: float  # of the run's tokens
    minDocShare: float = 0.0  # only start windows in documents at least this long, as a share of seqLen
    offload: bool = False  # checkpointed activations in CPU RAM
    checkpointing: bool = True  # recompute blocks in backward: less memory, more time


@dataclass(frozen=True)
class Schedule:
    totalTokens: int
    stages: tuple[Stage, ...]
    lr: float = 3e-4  # peak, unless --lr is given
    qualityShare: float = 0.0  # unless --quality-share is given


CORE_STAGES = (Stage(4096, 8, 0.80, checkpointing=False), Stage(32768, 1, 0.17, 0.25), Stage(131072, 1, 0.03, 0.25, True))
SCHEDULES = {
    # the stage shares are a first estimate, not tuned
    "core": Schedule(3_000_000_000, CORE_STAGES),
    "core-long": Schedule(6_000_000_000, CORE_STAGES),
    # a further round on a finished core (--init-from) with more long-context practice; budget, rate and shares are guesses
    "core-context": Schedule(600_000_000, (Stage(4096, 8, 0.60, checkpointing=False), Stage(32768, 1, 0.30, 0.25), Stage(131072, 1, 0.10, 0.25, True)), 1e-4),
    # one language, continued from a core checkpoint (--init-from); budget, rate and shares are guesses
    "specialist": Schedule(300_000_000, (Stage(4096, 8, 0.70, checkpointing=False), Stage(32768, 1, 0.25, 0.25), Stage(131072, 1, 0.05, 0.25, True)), 1e-4, 0.3),
    # the far-back retrieval experiment: 32k only, from a finished core (--init-from); budget and rate are guesses
    "retrieval": Schedule(50_000_000, (Stage(32768, 1, 1.0, 0.25),), 1e-4),
    # mixed lengths for far-back retrieval (--init-from, --retrieval-share); 128k comes before 32k so it trains above the
    # lowest learning rates; budget, rate and shares are guesses
    "core-retrieval": Schedule(300_000_000, (Stage(4096, 8, 0.40, checkpointing=False), Stage(131072, 1, 0.40, 0.25, True), Stage(32768, 1, 0.20, 0.25)), 1e-4),
    "memory": Schedule(262_144, (Stage(131072, 1, 1.0, 0.25, True),)),  # two steps at 128k, to read the peak memory
    "smoke": Schedule(36_864, (Stage(1024, 2, 1 / 3, checkpointing=False), Stage(4096, 1, 2 / 3, 0.25))),
    # smoke with doubled accumulation: one process doing what two do with "smoke" (tests/distributed-check.py)
    "smoke-pair": Schedule(36_864, (Stage(1024, 4, 1 / 3, checkpointing=False), Stage(4096, 2, 2 / 3, 0.25))),
    # the same two with activation offload in the second stage
    "smoke-offload": Schedule(36_864, (Stage(1024, 2, 1 / 3, checkpointing=False), Stage(4096, 1, 2 / 3, 0.25, True))),
    "smoke-offload-pair": Schedule(36_864, (Stage(1024, 4, 1 / 3, checkpointing=False), Stage(4096, 2, 2 / 3, 0.25, True))),
}


def stageSteps(schedule: Schedule, totalTokens: int, worldSize: int = 1) -> list[int]:
    """Optimizer steps per stage; each of worldSize processes reads stage.accumulate windows in a step."""
    return [max(1, round(totalTokens * stage.share / (stage.seqLen * stage.accumulate * worldSize))) for stage in schedule.stages]
