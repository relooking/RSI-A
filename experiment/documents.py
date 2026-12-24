from __future__ import annotations

import random
from dataclasses import asdict, dataclass

from .world import derive_seed
from .templates import train_templates


@dataclass(frozen=True)
class Record:
    text: str
    relation: str
    subject: str
    object: str
    template_id: str
    kind: str  # "statement" or "qa"
    provenance: str  # "external" for taught facts
    round: int

    def to_dict(self) -> dict:
        return asdict(self)


def wake_records(world, round_index: int = 1) -> list[Record]:
    rng = random.Random(derive_seed(world.seed, "wake-documents", round_index))
    records = []
    for relation, subject, obj in world.atomic_facts(round_index):
        k = world.exposure[(relation, subject)]
        for template_id, template in rng.sample(train_templates(relation), k):
            records.append(Record(
                text=template.format(s=subject, o=obj),
                relation=relation,
                subject=subject,
                object=obj,
                template_id=template_id,
                kind="qa" if "/train_qa/" in template_id else "statement",
                provenance="external",
                round=round_index,
            ))
    return records


def wake_set(world, round_index: int, replay_share: float) -> list[Record]:
    """A round's wake training set: the round's own documents,
    plus, from round 2, replay documents drawn uniformly without replacement from all earlier rounds'
    wake documents so that they make up `replay_share` of the set. Replay records keep their original
    round. Round 1 has no replay."""
    new = wake_records(world, round_index)
    if round_index == 1 or replay_share <= 0:
        return new
    earlier = [r for q in range(1, round_index) for r in wake_records(world, q)]
    n_replay = min(len(earlier), round(len(new) * replay_share / (1 - replay_share)))
    rng = random.Random(derive_seed(world.seed, "wake-replay", round_index))
    return new + rng.sample(earlier, n_replay)

PROBE_FACTS = 200
PROBE_STEPS = 100
PROBE_EVERY = 10
PROBE_LR = 3e-5
PROBE_TARGET = 0.90


def probe_facts(world, seed: int, n: int = PROBE_FACTS) -> list[tuple[str, str, str]]:
    """(relation, new person, object): n facts about n new people whose names collide with nothing in
    the world (any round) or the demo world."""
    rng = random.Random(derive_seed(seed, "probe-facts"))
    facts = []
    for i in range(n):
        person = f"L{i}"
        relation, objects = ("works_at", world.orgs) if i % 2 == 0 else ("born_in", world.cities)
        facts.append((relation, person, rng.choice(objects)))
    return facts


def probe_records(facts, steps: int, batch: int, seed: int) -> list[Record]:
    docs = [Record(text=t.format(s=s, o=o), relation=r, subject=s, object=o, template_id=tid,
                   kind="qa" if "/train_qa/" in tid else "statement", provenance="external", round=0)
            for r, s, o in facts for tid, t in train_templates(r)]
    out, n_pass = [], 0
    while len(out) < steps * batch:
        order = list(docs)
        random.Random(derive_seed(seed, "probe-order", n_pass)).shuffle(order)
        out += order
        n_pass += 1
    return out[:steps * batch]
