"""Relation schema of the synthetic world: names, entity types and derivation paths.

This module holds no facts and no answers. It is safe to import anywhere.
"""

from __future__ import annotations

ENTITY_TYPES = ("person", "org", "city", "country")

# Atomic relations, taught during wake with provenance "external": relation -> (subject type, object type).
ATOMIC = {
    "works_at": ("person", "org"),
    "born_in": ("person", "city"),
    "mentor": ("person", "person"),
    "headquartered_in": ("org", "city"),
    "located_in": ("city", "country"),
}
PERSON_ATOMIC = ("works_at", "born_in", "mentor")
GEOGRAPHY_ATOMIC = ("headquartered_in", "located_in")

# Derived relations are conclusions excluded from the factual wake: relation -> path of atomic relations.
DERIVED = {
    "works_in_city": ("works_at", "headquartered_in"),
    "born_in_country": ("born_in", "located_in"),
    "mentor_employer": ("mentor", "works_at"),
    "mentor_birth_city": ("mentor", "born_in"),
    "works_in_country": ("works_at", "headquartered_in", "located_in"),
    "mentor_work_city": ("mentor", "works_at", "headquartered_in"),
    "mentor_birth_country": ("mentor", "born_in", "located_in"),
}
DEPTH = {relation: len(path) for relation, path in DERIVED.items()}
DEPTH2 = tuple(r for r in DERIVED if DEPTH[r] == 2)
DEPTH3 = tuple(r for r in DERIVED if DEPTH[r] == 3)

# Depth-3 shortcuts: the derived relation
# formed by the first two atomic hops, asked about the query's own subject, then the last atomic hop.
# Only this prefix shortcut is used (works_in_country = works_in_city, then located_in).
SHORTCUT_PREFIX = {d3: d2 for d3 in DEPTH3 for d2 in DEPTH2 if DERIVED[d2] == DERIVED[d3][:2]}


def object_type(relation: str) -> str:
    """Entity type of a relation's answer."""
    if relation in ATOMIC:
        return ATOMIC[relation][1]
    return ATOMIC[DERIVED[relation][-1]][1]


def subject_type(relation: str) -> str:
    if relation in ATOMIC:
        return ATOMIC[relation][0]
    return ATOMIC[DERIVED[relation][0]][0]
