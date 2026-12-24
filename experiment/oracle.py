"""Follow the relation path on the graph."""
from __future__ import annotations

from .relations import ATOMIC, DERIVED


def answer(world, relation: str, subject: str) -> str | None:
    """The true object of (subject, relation), or None if the subject has no such fact."""
    if relation in ATOMIC:
        return world.relation_map(relation).get(subject)
    current = subject
    for step in DERIVED[relation]:
        current = world.relation_map(step).get(current)
        if current is None:
            return None
    return current


def premises(world, relation: str, subject: str) -> list[tuple[str, str, str]]:
    """The true atomic chain behind a query, as (subject, relation, object) triples."""
    path = (relation,) if relation in ATOMIC else DERIVED[relation]
    chain = []
    current = subject
    for step in path:
        obj = world.relation_map(step).get(current)
        if obj is None:
            return []
        chain.append((current, step, obj))
        current = obj
    return chain
