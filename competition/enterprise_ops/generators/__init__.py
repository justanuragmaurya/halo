"""Registry of 10 train templates (5 domains) and 5 structurally disjoint held-out eval domains."""

from __future__ import annotations

from typing import Callable

from competition.enterprise_ops.generators.eval_domains import EVAL_BUILDERS_BY_DOMAIN
from competition.enterprise_ops.generators.train_domains import TRAIN_BUILDERS_BY_DOMAIN
from competition.enterprise_ops.schema import OpsTask, SplitName

BuilderFn = Callable[[int, SplitName], OpsTask]

TRAIN_DOMAINS: tuple[str, ...] = tuple(TRAIN_BUILDERS_BY_DOMAIN.keys())
EVAL_DOMAINS: tuple[str, ...] = tuple(EVAL_BUILDERS_BY_DOMAIN.keys())


def generate_split(
    split: SplitName,
    *,
    per_domain: int,
    base_seed: int,
) -> list[OpsTask]:
    """Generate a deterministic, balanced split.

    - `train` and `pilot` draw strictly from the 5 train domains (10 templates).
    - `eval` draws strictly from the 5 structurally disjoint eval domains (unseen schemas & policies).
    """
    bmap = EVAL_BUILDERS_BY_DOMAIN if split == "eval" else TRAIN_BUILDERS_BY_DOMAIN
    domains = EVAL_DOMAINS if split == "eval" else TRAIN_DOMAINS
    tasks: list[OpsTask] = []
    for d_idx, dom in enumerate(domains):
        builders = bmap[dom]
        for i in range(per_domain):
            builder = builders[i % len(builders)]
            seed = base_seed + d_idx * 100_000 + i
            tasks.append(builder(seed, split))
    return tasks


def all_template_samples(seed_offset: int = 1000) -> list[OpsTask]:
    """Return one sample OpsTask for each of the 15 templates (10 train + 5 disjoint eval)."""
    samples: list[OpsTask] = []
    idx = 0
    for split, bmap in (("train", TRAIN_BUILDERS_BY_DOMAIN), ("eval", EVAL_BUILDERS_BY_DOMAIN)):
        for _dom, builders in bmap.items():
            for builder in builders:
                idx += 1
                samples.append(builder(seed_offset + idx, split))
    return samples
