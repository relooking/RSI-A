"""Deterministic synthetic world generator.

The world is fully determined by its seed. Round 1 builds the geography (fixed afterwards) and the
round's people. Attributes are assigned in exactly balanced shuffled lists, then repaired by
count-preserving swaps so that no person shares a training document with one of their derived
answers. Exposure levels are assigned in balanced shuffled lists.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from dataclasses import dataclass, field
from . import oracle
from .relations import DEPTH, DERIVED, GEOGRAPHY_ATOMIC, PERSON_ATOMIC

def derive_seed(*parts):
    text = ":".join(map(str, parts))
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)

@dataclass
class World:
    seed: int
    countries: list[str]
    cities: list[str]
    orgs: list[str]
    people: list[str]  # in the order introduced; mentors always come earlier
    located_in: dict[str, str]  # city -> country
    headquartered_in: dict[str, str]  # org -> city
    works_at: dict[str, str]  # person -> org
    born_in: dict[str, str]  # person -> city
    mentor: dict[str, str]  # person -> earlier person (person 0 has none)
    exposure: dict[tuple[str, str], int] = field(default_factory=dict)  # (relation, subject) -> k
    person_round: dict[str, int] = field(default_factory=dict)

    def relation_map(self, relation: str) -> dict[str, str]:
        return {
            "works_at": self.works_at,
            "born_in": self.born_in,
            "mentor": self.mentor,
            "headquartered_in": self.headquartered_in,
            "located_in": self.located_in,
        }[relation]

    def names_by_type(self) -> dict[str, list[str]]:
        return {"person": list(self.people), "org": list(self.orgs),
                "city": list(self.cities), "country": list(self.countries)}

    def all_names(self) -> list[str]:
        return self.countries + self.cities + self.orgs + self.people

    def atomic_facts(self, round_index: int = 1) -> list[tuple[str, str, str]]:
        """(relation, subject, object) for every taught fact of a round, in a fixed order."""
        facts = []
        if round_index == 1:
            facts += [("located_in", c, self.located_in[c]) for c in self.cities]
            facts += [("headquartered_in", o, self.headquartered_in[o]) for o in self.orgs]
        for p in self.people:
            if self.person_round.get(p) != round_index:
                continue
            for relation in PERSON_ATOMIC:
                obj = self.relation_map(relation).get(p)
                if obj is not None:
                    facts.append((relation, p, obj))
        return facts

    def upto(self, round_index: int) -> "World":
        """The world as known after round `round_index`'s wake: geography plus the people introduced in
        rounds 1..round_index. Mentors always come earlier, so the view is closed under every relation."""
        keep = [p for p in self.people if self.person_round[p] <= round_index]
        kept = set(keep)
        return World(
            seed=self.seed, countries=list(self.countries), cities=list(self.cities), orgs=list(self.orgs),
            people=keep, located_in=dict(self.located_in), headquartered_in=dict(self.headquartered_in),
            works_at={p: o for p, o in self.works_at.items() if p in kept},
            born_in={p: c for p, c in self.born_in.items() if p in kept},
            mentor={p: m for p, m in self.mentor.items() if p in kept},
            exposure={(r, s): k for (r, s), k in self.exposure.items() if r not in PERSON_ATOMIC or s in kept},
            person_round={p: r for p, r in self.person_round.items() if p in kept},
        )

    @property
    def rounds(self) -> int:
        return max(self.person_round.values())


def derived_queries(world: World, depths: tuple[int, ...] = (2,)) -> list[tuple[str, str]]:
    """(relation, person) for every derived query whose chain exists, in a fixed order."""
    queries = []
    for relation in DERIVED:
        if DEPTH[relation] not in depths:
            continue
        needs_mentor = DERIVED[relation][0] == "mentor"
        for p in world.people:
            if needs_mentor and p not in world.mentor:
                continue
            queries.append((relation, p))
    return queries


def _balanced(rng: random.Random, values: list[str], n: int) -> list[str]:
    """n values in which every value appears floor(n/len) or ceil(n/len) times, shuffled."""
    pool = list(values)
    rng.shuffle(pool)
    seq = (pool * (n // len(pool) + 1))[:n]
    rng.shuffle(seq)
    return seq


def _assign_mentors(rng: random.Random, people: list[str], works_at: dict, born_in: dict, headq: dict,
                    start: int = 1, existing: dict | None = None) -> dict:
    """Each person from index `start` on gets an earlier person as mentor (round 1: every person after
    the first; later rounds: each new person, from all earlier people).

    Picks the least-loaded candidate so that mentor-derived answers stay balanced across
    organisations and cities, preferring candidates that create no shortcut conflict. Loads start from
    the `existing` mentor assignments of earlier rounds.
    """
    mentor: dict[str, str] = {}
    mentees, org_load, city_load = Counter(), Counter(), Counter()
    for chosen in (existing or {}).values():
        mentees[chosen] += 1
        org_load[works_at[chosen]] += 1
        city_load[born_in[chosen]] += 1
    for i in range(start, len(people)):
        person = people[i]
        candidates = people[:i]
        clean = [m for m in candidates
                 if works_at[m] != works_at[person]
                 and born_in[m] != born_in[person]
                 and headq[works_at[m]] != born_in[person]]
        pool = clean or candidates

        def load(m):
            return org_load[works_at[m]] + city_load[born_in[m]] + 2 * mentees[m]

        best = min(load(m) for m in pool)
        chosen = rng.choice([m for m in pool if load(m) == best])
        mentor[person] = chosen
        mentees[chosen] += 1
        org_load[works_at[chosen]] += 1
        city_load[born_in[chosen]] += 1
    return mentor


def shortcut_conflicts(world: World, people: list[str] | None = None) -> list[tuple[str, str]]:
    """People (default: everyone) who would share a training document with one of their derived answers.

    A person's own documents name their employer, birth city and mentor. None of these may equal
    one of the person's derived answers (any depth).
    """
    conflicts = []
    for p in world.people if people is None else people:
        own = {world.works_at.get(p), world.born_in.get(p), world.mentor.get(p)} - {None}
        for relation in DERIVED:
            ans = oracle.answer(world, relation, p)
            if ans is not None and ans in own:
                conflicts.append((p, relation))
    return conflicts


def _repair_shortcuts(rng: random.Random, world: World, max_iterations: int = 20_000,
                      movable: list[str] | None = None) -> None:
    """Swap attributes between people with equal mentee counts until no conflicts remain.

    Swaps keep every attribute's counts exact, and equal mentee counts keep mentor-derived
    answer counts exact too. Only `movable` people (default: everyone; later rounds: the round's new
    people) are checked and swapped, so earlier rounds never change. A swap can only create conflicts
    for the swapped people and their mentees, who are movable too.
    """
    # Which of the person's own attributes can break each kind of conflict.
    fixes = {"works_in_city": ("born_in", "works_at"), "mentor_birth_city": ("born_in",),
             "mentor_work_city": ("born_in",), "mentor_employer": ("works_at",)}
    people = world.people if movable is None else movable
    mentees = Counter(world.mentor.values())
    conflicts = shortcut_conflicts(world, people)
    for _ in range(max_iterations):
        if not conflicts:
            return
        person, relation = rng.choice(conflicts)
        attr = rng.choice(fixes.get(relation, ("born_in", "works_at")))
        partners = [q for q in people if q != person and mentees[q] == mentees[person]]
        other = rng.choice(partners or [q for q in people if q != person])
        mapping = getattr(world, attr)
        mapping[person], mapping[other] = mapping[other], mapping[person]
        new_conflicts = shortcut_conflicts(world, people)
        if len(new_conflicts) <= len(conflicts):  # sideways moves let the search leave plateaus
            conflicts = new_conflicts
        else:
            mapping[person], mapping[other] = mapping[other], mapping[person]
    raise RuntimeError(f"shortcut repair did not converge; {len(conflicts)} conflicts remain")


def _assign_exposure(rng: random.Random, world: World, levels: list[int], geography_level: int) -> None:
    for relation in GEOGRAPHY_ATOMIC:
        for subject in world.relation_map(relation):
            world.exposure[(relation, subject)] = geography_level
    for relation in PERSON_ATOMIC:
        subjects = [p for p in world.people if p in world.relation_map(relation)]
        ks = [levels[i % len(levels)] for i in range(len(subjects))]
        rng.shuffle(ks)
        for subject, k in zip(subjects, ks):
            world.exposure[(relation, subject)] = k


def _add_round(world: World, round_index: int, cfg: dict) -> None:
    """Rounds 2 and later: the round's new people, with balanced employers and
    birth cities, mentors drawn from all earlier people, shortcut repair among the new people only, and
    balanced exposure levels. Earlier rounds and the geography never change."""
    seed, n_people = world.seed, cfg["people"]["per_round"]
    new = [f"P{i}" for i in range(len(world.people), len(world.people)+n_people)]
    rng = random.Random(derive_seed(seed, "attributes", round_index))
    world.works_at.update(zip(new, _balanced(rng, world.orgs, n_people)))
    world.born_in.update(zip(new, _balanced(rng, world.cities, n_people)))
    start = len(world.people)
    world.people.extend(new)
    world.mentor.update(_assign_mentors(random.Random(derive_seed(seed, "mentors", round_index)), world.people,
                                        world.works_at, world.born_in, world.headquartered_in,
                                        start=start, existing=dict(world.mentor)))
    world.person_round.update({p: round_index for p in new})
    _repair_shortcuts(random.Random(derive_seed(seed, "repair", round_index)), world, movable=new)
    levels = list(cfg["exposure"]["levels"])
    rng = random.Random(derive_seed(seed, "exposure", round_index))
    for relation in PERSON_ATOMIC:
        subjects = [p for p in new if p in world.relation_map(relation)]
        ks = [levels[i % len(levels)] for i in range(len(subjects))]
        rng.shuffle(ks)
        for subject, k in zip(subjects, ks):
            world.exposure[(relation, subject)] = k


def build_world(seed: int, rounds: int = 1) -> World:
    """Ordinal IDs replace the original name generator. Fact RNGs are separate."""
    cfg = {'geography': {'countries': 15, 'cities_per_country': 3, 'orgs_per_city': 2}, 'people': {'per_round': 400}, 'exposure': {'levels': [1, 2, 4, 8], 'geography': 8}}
    geo, n_people = cfg["geography"], cfg["people"]["per_round"]
    countries = [f"K{i}" for i in range(15)]
    cities = [f"C{i}" for i in range(45)]
    orgs = [f"O{i}" for i in range(90)]
    people = [f"P{i}" for i in range(n_people)]


    located_in = {c: countries[i // geo["cities_per_country"]] for i, c in enumerate(cities)}
    headquartered_in = {o: cities[i // geo["orgs_per_city"]] for i, o in enumerate(orgs)}

    rng = random.Random(derive_seed(seed, "attributes"))
    works_at = dict(zip(people, _balanced(rng, orgs, len(people))))
    born_in = dict(zip(people, _balanced(rng, cities, len(people))))
    mentor = _assign_mentors(random.Random(derive_seed(seed, "mentors")), people, works_at, born_in, headquartered_in)

    world = World(seed=seed, countries=countries, cities=cities, orgs=orgs, people=people,
                  located_in=located_in, headquartered_in=headquartered_in,
                  works_at=works_at, born_in=born_in, mentor=mentor,
                  person_round={p: 1 for p in people})
    _repair_shortcuts(random.Random(derive_seed(seed, "repair")), world)
    _assign_exposure(random.Random(derive_seed(seed, "exposure")), world,
                     list(cfg["exposure"]["levels"]), cfg["exposure"]["geography"])
    for round_index in range(2, rounds + 1):
        _add_round(world, round_index, cfg)
    return world
