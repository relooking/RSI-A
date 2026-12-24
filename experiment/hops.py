from __future__ import annotations

from .world import derive_seed

from .relations import ATOMIC, DERIVED, SHORTCUT_PREFIX, object_type
from .templates import COMPOSITION_DERIVED_HOP, COMPOSITION_HOP

"""Entity-name normalisation and exact match for free-generation evaluation (never teacher forcing)."""


import re
import unicodedata

_TRAILING = " .,;:!?\"'`"


def normalise(text: str) -> str:
    """NFKC, lowercase, collapse whitespace, trim punctuation, strip a leading 'the'."""
    t = unicodedata.normalize("NFKC", text).lower()
    t = re.sub(r"\s+", " ", t).strip().strip(_TRAILING).strip()
    if t.startswith("the "):
        t = t[4:]
    return t


def exact_match(prediction: str | None, gold: str) -> bool:
    return prediction is not None and normalise(prediction) == normalise(gold)


def first_line(generated: str) -> str:
    """A direct answer is the generated text up to the first newline."""
    return generated.split("\n", 1)[0].strip()


class EntityIndex:
    """Known entity names and types, looked up by normalised name."""

    def __init__(self, names_by_type: dict[str, list[str]]):
        self._index: dict[str, tuple[str, str]] = {}
        for entity_type, names in names_by_type.items():
            for name in names:
                self._index[normalise(name)] = (name, entity_type)
        self._word_patterns = [(re.compile(rf"(?<!\w){re.escape(key)}(?!\w)"), entry)
                               for key, entry in self._index.items()]

    def lookup(self, text: str) -> tuple[str, str] | None:
        return self._index.get(normalise(text))


HOP_STOP = ["\n"]
ROUTES = ("atomic", "shortcut")


def hop_question(step: str, subject: str) -> str:
    template = COMPOSITION_HOP[step] if step in ATOMIC else COMPOSITION_DERIVED_HOP[step]
    return template.format(s=subject)


def resolve_answer(prediction: str, relation: str, index) -> str | None:
    """The known entity a hop's answer names: an exact match after normalisation, of the hop
    relation's object type. None otherwise (the chain stops)."""
    entry = index.lookup(prediction)
    if entry is None or entry[1] != object_type(relation):
        return None
    return entry[0]


def path_of(relation: str, route: str = "atomic") -> tuple[str, ...]:
    if route == "atomic":
        return DERIVED[relation]
    if route == "shortcut":
        if relation not in SHORTCUT_PREFIX:
            raise ValueError(f"{relation} has no shortcut. only depth-3 relations do")
        return (SHORTCUT_PREFIX[relation], DERIVED[relation][-1])
    raise ValueError(f"unknown route {route!r}")


def hop_answers(chain: dict, path=None) -> list[str | None]:
    """The resolved answer of each hop, None where the chain did not get that far. `path` is for
    sampled chains, which share their query's path."""
    path = chain["path"] if path is None else path
    return [chain.get(f"hop{k}_answer") for k in range(1, len(path) + 1)]


def prompts_used(chain: dict, path=None) -> int:
    """How many hop questions a chain asked."""
    path = chain["path"] if path is None else path
    return sum(chain.get(f"hop{k}_output") is not None for k in range(1, len(path) + 1))


def _new(relation: str, subject: str, route: str) -> dict:
    return {"relation": relation, "subject": subject, "route": route, "path": list(path_of(relation, route))}


def _finish(chain: dict, n_hops: int) -> dict:
    for k in range(1, n_hops + 1):
        chain.setdefault(f"hop{k}_output", None)
        chain.setdefault(f"hop{k}_answer", None)
    answers = [chain[f"hop{k}_answer"] for k in range(1, n_hops + 1)]
    chain["stopped_at"] = next((k for k, a in enumerate(answers, 1) if a is None), None)
    chain["complete"] = chain["stopped_at"] is None
    chain["conclusion"] = answers[-1]
    return chain


def _routes(queries, routes) -> list[str]:
    routes = ["atomic"] * len(queries) if routes is None else list(routes)
    if len(routes) != len(queries):
        raise ValueError("one route per query")
    return routes


def greedy_chains(generator, index, prefix: str, queries, max_new_tokens: int, routes=None) -> list[dict]:
    """One greedy chain per (relation, subject) query, in the given order, on its route (atomic unless
    given): hop 1 for every chain, then each later hop for the chains that continue."""
    chains = [_new(r, s, route) for (r, s), route in zip(queries, _routes(queries, routes))]
    going = chains
    for k in range(1, max((len(c["path"]) for c in chains), default=0) + 1):
        going = [c for c in going if len(c["path"]) >= k and (k == 1 or c[f"hop{k - 1}_answer"] is not None)]
        if not going:
            break
        subjects = [c["subject"] if k == 1 else c[f"hop{k - 1}_answer"] for c in going]
        outputs = generator.greedy([prefix + hop_question(c["path"][k - 1], s) for c, s in zip(going, subjects)],
                                   max_new_tokens, stop=HOP_STOP)
        for c, out in zip(going, outputs):
            c[f"hop{k}_output"] = out
            c[f"hop{k}_answer"] = resolve_answer(first_line(out), c["path"][k - 1], index)
    return [_finish(c, len(c["path"])) for c in chains]


def sampled_chains(generator, index, prefix: str, queries, n: int, temperature: float, seed: int,
                   max_new_tokens: int, routes=None) -> list[dict]:
    """n independent sampled chains per query (arm A3), on its route: hop 1 sampled n times. each chain
    whose hop k-1 names a known entity asks hop k about that chain's own answer, sampled once. Hop k's
    samples are seeded derive_seed(seed, f"hop{k}")."""
    out = [{**_new(r, s, route), "samples": []} for (r, s), route in zip(queries, _routes(queries, routes))]
    if not out:
        return out
    hop1 = generator.sample([prefix + hop_question(q["path"][0], q["subject"]) for q in out], n,
                            max_new_tokens, temperature, derive_seed(seed, "hop1"), stop=HOP_STOP)
    for q, texts in zip(out, hop1):
        q["samples"] = [{"hop1_output": t, "hop1_answer": resolve_answer(first_line(t), q["path"][0], index)}
                        for t in texts]
    for k in range(2, max(len(q["path"]) for q in out) + 1):
        going = [(q, smp) for q in out if len(q["path"]) >= k for smp in q["samples"]
                 if smp.get(f"hop{k - 1}_answer") is not None]
        if not going:
            break
        texts_k = generator.sample([prefix + hop_question(q["path"][k - 1], smp[f"hop{k - 1}_answer"])
                                    for q, smp in going], 1, max_new_tokens, temperature,
                                   derive_seed(seed, f"hop{k}"), stop=HOP_STOP)
        for (q, smp), texts in zip(going, texts_k):
            smp[f"hop{k}_output"] = texts[0]
            smp[f"hop{k}_answer"] = resolve_answer(first_line(texts[0]), q["path"][k - 1], index)
    for q in out:
        for smp in q["samples"]:
            _finish(smp, len(q["path"]))
    return out
