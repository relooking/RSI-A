"""Seeded selection and evaluation supports."""
from __future__ import annotations

import random

from .world import derive_seed
from .world import derived_queries


def candidate_pool(world_view, seed: int, round_index: int, size: int, depth3: int = 0) -> list[tuple[str, str]]:
    """world_view: the world as known after the round's wake (World.upto(round_index))."""
    queries = derived_queries(world_view, depths=(2,))
    random.Random(derive_seed(seed, "candidate-pool", round_index)).shuffle(queries)
    if round_index < 2 or depth3 <= 0:
        return queries[:size]
    deep = [q for q in derived_queries(world_view, depths=(3,)) if world_view.person_round[q[1]] < round_index]
    random.Random(derive_seed(seed, "candidate-pool-depth3", round_index)).shuffle(deep)
    deep = deep[:min(depth3, size)]
    mixed = queries[:size - len(deep)] + deep
    random.Random(derive_seed(seed, "candidate-pool-mix", round_index)).shuffle(mixed)
    return mixed


def fixed_panel(world, seed: int, size: int) -> list[tuple[str, str]]:
    """A fixed panel of round-1 depth-2 queries (compounding measure and gate probes), the same in every
    round and arm of a seed."""
    queries = derived_queries(world.upto(1), depths=(2,))
    return sorted(random.Random(derive_seed(seed, "fixed-panel")).sample(queries, min(size, len(queries))))


def depth3_panel(world, seed: int, size: int | None = None) -> list[tuple[str, str]]:
    """The fixed depth-3 panel: every depth-3 query about round-1 people (size None), chained both ways
    on every arm's model each round. A smaller seeded sample only for tiny driver checks."""
    queries = derived_queries(world.upto(1), depths=(3,))
    if size is not None and size < len(queries):
        queries = random.Random(derive_seed(seed, "depth3-panel")).sample(queries, size)
    return sorted(queries)
