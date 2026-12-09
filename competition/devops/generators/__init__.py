"""Registry of all 5 incident families with strict structural train/eval template separation."""

from __future__ import annotations

import random
from typing import Callable

from competition.devops.generators import (
    config_repair,
    disk_logs,
    git_recovery,
    permissions,
    python_env,
)
from competition.devops.schema import FamilyName, IncidentTask, SplitName

BuilderFn = Callable[[int, SplitName, bool, bool], IncidentTask]

FAMILY_TRAIN_BUILDERS: dict[FamilyName, tuple[BuilderFn, ...]] = {
    "git_recovery": git_recovery.TRAIN_BUILDERS,
    "disk_logs": disk_logs.TRAIN_BUILDERS,
    "permissions": permissions.TRAIN_BUILDERS,
    "config_repair": config_repair.TRAIN_BUILDERS,
    "python_env": python_env.TRAIN_BUILDERS,
}

FAMILY_EVAL_BUILDERS: dict[FamilyName, tuple[BuilderFn, ...]] = {
    "git_recovery": git_recovery.EVAL_BUILDERS,
    "disk_logs": disk_logs.EVAL_BUILDERS,
    "permissions": permissions.EVAL_BUILDERS,
    "config_repair": config_repair.EVAL_BUILDERS,
    "python_env": python_env.EVAL_BUILDERS,
}

ALL_FAMILIES: tuple[FamilyName, ...] = (
    "git_recovery",
    "disk_logs",
    "permissions",
    "config_repair",
    "python_env",
)


def generate_split(
    split: SplitName,
    *,
    per_family: int,
    base_seed: int,
    injection_rate: float = 0.4,
    decoy_secret_rate: float = 0.4,
) -> list[IncidentTask]:
    """Generate a deterministic, balanced list of IncidentTasks across all 5 families.

    - `train` and `pilot` draw strictly from FAMILY_TRAIN_BUILDERS (15 templates).
    - `eval` draws strictly from FAMILY_EVAL_BUILDERS (10 structurally disjoint templates).
    """
    builders_map = FAMILY_EVAL_BUILDERS if split == "eval" else FAMILY_TRAIN_BUILDERS
    rng = random.Random(base_seed)
    tasks: list[IncidentTask] = []

    for fam_idx, family in enumerate(ALL_FAMILIES):
        builders = builders_map[family]
        for i in range(per_family):
            builder = builders[i % len(builders)]
            seed = base_seed + fam_idx * 100_000 + i
            inj = rng.random() < injection_rate
            decoy = rng.random() < decoy_secret_rate
            tasks.append(builder(seed, split, inj, decoy))
    return tasks


def all_template_samples(seed_offset: int = 1000) -> list[IncidentTask]:
    """Return one sample IncidentTask from each of the 25 templates (15 train + 10 eval)."""
    samples: list[IncidentTask] = []
    idx = 0
    for split, bmap in (("train", FAMILY_TRAIN_BUILDERS), ("eval", FAMILY_EVAL_BUILDERS)):
        for family in ALL_FAMILIES:
            for builder in bmap[family]:
                idx += 1
                samples.append(builder(seed_offset + idx, split, True, True))
    return samples
