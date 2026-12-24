from __future__ import annotations

import random
from collections import Counter

from .world import derive_seed

from .documents import Record
from .relations import DERIVED, PERSON_ATOMIC, object_type
from .templates import CONSOLIDATION_QA, CONSOLIDATION_STATEMENTS

PROVENANCE = {"A2": "model", "A3": "model", "A6": "oracle"}
SHARES = {"conclusions": 5000, "general": 100}  # basis points of each batch. rehearsal takes the rest (49%)
SCHEMES = ("uniform", "targeted", "mixed")
ANSWER_FACTS = {"city": ("born_in", "works_at"), "org": ("works_at",), "country": ("born_in", "works_at")}


def batch_counts(step: int, batch: int, shares: dict[str, int] | None = None) -> dict[str, int]:
    """How many items of each kind step `step` (0-based) takes: conclusions and general text by
    cumulative floors (basis points. 50/49/1 by default), rehearsal the remainder."""
    shares = shares or SHARES
    counts = {name: (bp * batch * (step + 1)) // 10_000 - (bp * batch * step) // 10_000 for name, bp in shares.items()}
    counts["rehearsal"] = batch - counts["conclusions"] - counts["general"]
    return counts


def _forms(relation: str):
    forms = [(f"{relation}/consol_stmt/{i}", t, "statement") for i, t in enumerate(CONSOLIDATION_STATEMENTS[relation])]
    return forms + [(f"{relation}/consol_qa/{i}", t, "qa") for i, t in enumerate(CONSOLIDATION_QA[relation])]


def _render(relation: str, subject: str, obj: str, provenance: str, round_index: int) -> list[Record]:
    return [Record(text=template.format(s=subject, o=obj), relation=relation, subject=subject, object=obj,
                   template_id=template_id, kind=kind, provenance=provenance, round=round_index)
            for template_id, template, kind in _forms(relation)]


def conclusion_records(arm: str, accepted: list[dict], round_index: int) -> list[Record]:
    """Each accepted conclusion with each of its relation's consolidation templates."""
    return [rec for a in accepted for rec in _render(a["relation"], a["subject"], a["object"], PROVENANCE[arm], round_index)]


def ledger_records(entries: list[dict], round_index: int) -> list[Record]:
    """Earlier ledger entries rendered with the consolidation templates, keeping their provenance."""
    return [rec for e in entries for rec in _render(e["relation"], e["subject"], e["object"], e["provenance"], round_index)]


def general_records(paragraphs, round_index: int) -> list[Record]:
    return [Record(text=p, relation="general_text", subject="", object="", template_id=f"general/{i}",
                   kind="general", provenance="external", round=round_index) for i, p in enumerate(paragraphs)]


def _cycle(items: list, *seed_parts):
    """Seeded passes over `items`, each pass freshly shuffled."""
    if not items:
        raise ValueError(f"nothing to cycle for {seed_parts}")
    n_pass = 0
    while True:
        order = list(items)
        random.Random(derive_seed(*seed_parts, n_pass)).shuffle(order)
        yield from order
        n_pass += 1


def _priorities(doc: Record, named_mentor: str | None) -> list[list[tuple[str, str]]]:
    """(atomic relation, person) facts for one conclusion document, as priority levels: the subject's
    fact matching the answer type, the named mentor's fact on the path, then the subject's other matching
    fact."""
    rels = ANSWER_FACTS[object_type(doc.relation)]
    levels = [[(rels[0], doc.subject)]]
    path = DERIVED[doc.relation]
    levels.append([(path[1], named_mentor)] if path[0] == "mentor" and named_mentor else [])
    levels.append([(r, doc.subject) for r in rels[1:]])
    return levels


def _profile(doc: Record, named_mentor: str | None) -> list[tuple[str, tuple[str, str]]]:
    """Targeted rehearsal for one conclusion document, as (role, (atomic relation, person)) in order: the
    subject's person fact matching the answer type, the subject's other person facts (mentor included),
    then, for mentor relations, the named mentor's fact on the path."""
    first = ANSWER_FACTS[object_type(doc.relation)][0]
    facts = [("subject", (first, doc.subject))]
    facts += [("subject", (rel, doc.subject)) for rel in PERSON_ATOMIC if rel != first]
    path = DERIVED[doc.relation]
    if path[0] == "mentor" and named_mentor:
        facts.append(("named_mentor", (path[1], named_mentor)))
    return facts


class _Targeted:
    """Retrieve wake documents of the facts the step's conclusion documents name."""

    def __init__(self, rehearsal: list[Record], accepted: list[dict]):
        self.docs: dict[tuple[str, str], list[Record]] = {}
        for rec in rehearsal:
            if rec.relation in PERSON_ATOMIC:
                self.docs.setdefault((rec.relation, rec.subject), []).append(rec)
        self.cursor: dict[tuple[str, str], int] = {}
        self.named = {(a["relation"], a["subject"]): a.get("named_mentor") for a in accepted}
        self.facts_used: set = set()

    def _next_doc(self, fact: tuple[str, str]) -> Record:
        k = self.cursor.get(fact, 0)
        self.cursor[fact] = k + 1
        self.facts_used.add(fact)
        return self.docs[fact][k % len(self.docs[fact])]

    def take(self, conclusion_docs: list[Record], n: int) -> list[Record]:
        chosen: list[tuple[str, str]] = []
        per_doc = [_priorities(d, self.named.get((d.relation, d.subject))) for d in conclusion_docs]
        for level in range(3):
            for levels in per_doc:
                for fact in levels[level]:
                    if len(chosen) < n and fact not in chosen and fact in self.docs:
                        chosen.append(fact)
        return [self._next_doc(fact) for fact in chosen]


def _levels(profile: list[tuple[str, tuple[str, str]]]) -> list[list[tuple[str, tuple[str, str]]]]:
    """A _profile split into three levels: the matching fact, the subject's other person
    facts, the named mentor's path fact."""
    return [profile[:1], [p for p in profile[1:] if p[0] == "subject"], [p for p in profile if p[0] == "named_mentor"]]


class _Profiles(_Targeted):
    """Mixed rehearsal takes the matching fact
    of each of the step's conclusion documents in order. then, while slots remain, the subjects' other
    person facts. then the named mentors' path facts. Facts already chosen in the step are skipped."""

    def __init__(self, rehearsal: list[Record], accepted: list[dict]):
        super().__init__(rehearsal, accepted)
        self.docs_by_role: Counter = Counter()      # "role:relation" -> documents
        self.facts_by_role: dict[str, set] = {}     # "role:relation" -> distinct facts

    def take(self, conclusion_docs: list[Record], n: int) -> list[Record]:
        chosen: list[tuple[str, str]] = []
        per_doc = [_levels(_profile(d, self.named.get((d.relation, d.subject)))) for d in conclusion_docs]
        for level in range(3):
            for levels in per_doc:
                for role, fact in levels[level]:
                    if len(chosen) < n and fact not in chosen and fact in self.docs:
                        chosen.append(fact)
                        key = f"{role}:{fact[0]}"
                        self.docs_by_role[key] += 1
                        self.facts_by_role.setdefault(key, set()).add(fact)
        return [self._next_doc(fact) for fact in chosen]


def consolidation_records(arm: str, accepted: list[dict], rehearsal: list[Record], general: list[Record],
                          steps: int, batch: int, seed: int, round_index: int, scheme: str = "uniform",
                          earlier: list[dict] | None = None, ledger_replay: float = 0.0,
                          shares: dict[str, int] | None = None) -> tuple[list[Record], dict]:
    """The exact training sequence: steps x batch records in batch order, and a summary of the mix.
    `earlier`: the arm's ledger entries from rounds before this one (targeted and mixed schemes only).
    `shares`: basis points of conclusions and general text (50/49/1)."""
    if arm == "A0":
        raise ValueError("A0 makes no update during sleep")
    if scheme not in SCHEMES:
        raise ValueError(f"unknown rehearsal scheme {scheme!r}")
    conclusions = conclusion_records(arm, accepted, round_index) if arm != "A1" else []
    fill_with_rehearsal = not conclusions
    targeted = scheme in ("targeted", "mixed") and not fill_with_rehearsal
    mixed = scheme == "mixed" and targeted
    c_stream = _cycle(conclusions, seed, "consolidation-conclusions", arm, round_index) if conclusions else None
    r_stream = _cycle(rehearsal, seed, "consolidation-rehearsal", round_index)
    g_stream = _cycle(general, seed, "consolidation-general", round_index)
    replayed = ledger_records(earlier or [], round_index) if targeted else []
    l_stream = _cycle(replayed, seed, "consolidation-ledger", arm, round_index) if replayed else None
    picker = (_Profiles if mixed else _Targeted)(rehearsal, accepted) if targeted else None
    out = []
    used = {"conclusions": 0, "rehearsal": 0, "general": 0, "rehearsal_targeted": 0, "rehearsal_ledger": 0,
            "rehearsal_uniform": 0}
    if mixed:
        used["rehearsal_fill"] = 0  # uniform documents filling (a)'s shortfall. (c) is rehearsal_uniform
    slots = {"a": 0, "c": 0}       # balance odd remainders between targeted and uniform
    for step in range(steps):
        counts = batch_counts(step, batch, shares)
        if fill_with_rehearsal:
            counts["rehearsal"] += counts.pop("conclusions")
            counts["conclusions"] = 0
        step_conclusions = [next(c_stream) for _ in range(counts["conclusions"])]
        if targeted:
            n_ledger = round(counts["rehearsal"] * ledger_replay) if l_stream else 0
            ledger_docs = [next(l_stream) for _ in range(n_ledger)]
            rest = counts["rehearsal"] - n_ledger
            if mixed:
                n_a = rest // 2 + (rest % 2 if slots["a"] <= slots["c"] else 0)
                slots["a"], slots["c"] = slots["a"] + n_a, slots["c"] + rest - n_a
                named_docs = picker.take(step_conclusions, n_a)
                uniform_docs = [next(r_stream) for _ in range(rest - n_a)]
                fill = [next(r_stream) for _ in range(n_a - len(named_docs))]
                rehearsal_docs = named_docs + ledger_docs + uniform_docs + fill
                used["rehearsal_uniform"] += len(uniform_docs)
                used["rehearsal_fill"] += len(fill)
            else:
                named_docs = picker.take(step_conclusions, rest)
                fill = [next(r_stream) for _ in range(rest - len(named_docs))]
                rehearsal_docs = named_docs + ledger_docs + fill
                used["rehearsal_uniform"] += len(fill)
            used["rehearsal_targeted"] += len(named_docs)
            used["rehearsal_ledger"] += len(ledger_docs)
        else:
            rehearsal_docs = [next(r_stream) for _ in range(counts["rehearsal"])]
            used["rehearsal_uniform"] += len(rehearsal_docs)
        out += step_conclusions + rehearsal_docs + [next(g_stream) for _ in range(counts["general"])]
        for name in ("conclusions", "rehearsal", "general"):
            used[name] += counts[name]
    items = {k: used[k] for k in ("conclusions", "rehearsal", "general")}
    summary = {"steps": steps, "batch": batch, "items": items, "rehearsal_parts": {k: used[k] for k in used if k.startswith("rehearsal_")},
               "scheme": scheme if not fill_with_rehearsal else "uniform", "accepted": len(accepted),
               "distinct_conclusion_records": len(conclusions), "filled_with_rehearsal": fill_with_rehearsal,
               "passes_over_conclusions": used["conclusions"] / len(conclusions) if conclusions else 0.0,
               "distinct_facts_targeted": len(picker.facts_used) if picker else 0,
               "ledger_records_replayable": len(replayed)}
    if shares:
        summary["shares_bp"] = dict(shares)
    if mixed:  # the dose of (a) by role and relation: documents, and distinct facts reached
        summary["targeted_docs_by_role"] = dict(sorted(picker.docs_by_role.items()))
        summary["targeted_facts_by_role"] = {k: len(v) for k, v in sorted(picker.facts_by_role.items())}
    return out, summary
