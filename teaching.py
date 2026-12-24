"""Oracle teaching and rehearsal from eight retained resolutions per request."""
from collections import Counter
from itertools import product

from experiment.worked import PATHS
from analysis import check, graph, groups, index, outcome, vote

ARMS = ("worked", "separate")
STAGES = ("teaching", "rehearsal")
FIELDS = ("bare", "reason", "paraphrase", "final", "atomic_final")


def gate(text):
    answers = text.split()
    check(len(answers) == 8 and all(x in ("*", "-") or
          (x[0] in "EPCOK" and x[1:].isdigit()) for x in answers), "Invalid response")
    return vote(answers)


def teaching(folder, result):
    worlds = range(64200, 64208)
    bank = groups(folder, "bank", "world", worlds)
    schedules = groups(folder, "schedule", "world", worlds)
    trials = groups(folder, "teaching", "world", worlds)
    imposed = groups(folder, "imposed", "world", worlds)
    for w in worlds:
        cases = {(x["relation"], x["person"]) for x in trials[w]}
        check(Counter(rel for rel, s in cases) == {"birth": 40, "work": 40}, "Invalid worked denominator")
        g = graph(w)
        taught = {(x["relation"], x["person"]) for x in bank[w]}
        check(Counter(rel for rel, s in taught) == {"birth": 40, "work": 40}, "Invalid training bank")
        index(bank[w], "item", [(str(i),) for i in range(160)])
        index(bank[w], "relation person wording", [(*k, f) for k, f in product(taught, "01")])
        def roles(sample):
            return {person for rel, s in sample for person in (s, g.mentor[s])}
        check(roles(taught).isdisjoint(roles(cases)), "Teaching leakage")
        for rel, (attr, geo, prefix) in PATHS.items():
            def histogram(sample):
                return Counter(g.relation_map(attr)[g.mentor[s]] for r, s in sample if r == rel)
            check(histogram(taught) == histogram(cases), "Unmatched truths")
        check(len(schedules[w]) == 852, "Missing steps")
        for stage, steps, width, dose in (("teaching", 500, 16, 50), ("rehearsal", 352, 5, 11)):
            batches = [x for x in schedules[w] if x["stage"] == stage]
            check([int(x["step"]) for x in batches] == list(range(steps)), "Step order")
            check(all(len(x["items"].split()) == width for x in batches), "Focal batch size")
            counts = Counter(int(i) for x in batches for i in x["items"].split())
            check(counts == {i: dose for i in range(160)}, "Unequal presentation dose")
        keys = [(*k, t, a) for k, t, a in product(cases, STAGES, ARMS)]
        items = index(trials[w], "relation person stage arm", keys)
        counts = Counter()
        for rel, s in cases:
            initial = items[rel, s, "teaching", "worked"]
            attr, geo, prefix = PATHS[rel]
            mentor = g.mentor[s]
            middle = g.relation_map(attr)[mentor]
            check((initial["mentor"], initial["middle"], initial["gold"], initial["own"]) ==
                  (mentor, middle, g.relation_map(geo)[middle], g.relation_map(attr)[s]), "Invalid composition")
            for t, a in product(STAGES, ARMS):
                row = items[rel, s, t, a]
                check(all(row[k] == initial[k] for k in ("own", "middle", "gold", "mentor")), "Truth changed")
                for k in ("atomic_first", "atomic_middle"):
                    gate(row[k])
                for k in FIELDS:
                    value = gate(row[k])
                    gold = row["gold" if k.endswith("final") else "middle"]
                    counts[t, a, k, outcome(value, gold)] += 1
                if gate(row["bare"]) == row["middle"] and gate(row["paraphrase"]) == row["own"]:
                    counts[t, a, "switch"] += 1
        for t, a in product(STAGES, ARMS):
            values = {k+"_"+z: counts[t, a, k, z] for k in FIELDS for z in "CFX"}
            result.row("wording", world=w, stage=t, arm=a, requests=80,
                       bare_correct_to_own=counts[t, a, "switch"], **values)
        for k in ("bare", "reason", "paraphrase"):
            result.add("teaching."+k, w, 100*(counts["teaching", "worked", k, "C"]
                                             -counts["teaching", "separate", k, "C"])/80)
        rw, rs, aw, ass = [counts["rehearsal", a, k, "C"] for k, a in product(("final", "atomic_final"), ARMS)]
        result.row("worked", world=w, requests=80, regen_worked=rw, regen_separate=rs,
                   atomic_worked=aw, atomic_separate=ass)
        for name, diff in (("regen", rw-rs), ("atomic", aw-ass), ("interaction", rw-rs-aw+ass),
                           ("worked_gap", rw-aw), ("false", counts["rehearsal", "worked", "final", "F"]
                            - counts["rehearsal", "separate", "final", "F"])):
            result.add("worked."+name, w, 100*diff/80)
        arms = ARMS[:1] if w == 64202 else ARMS
        modes = ("correct", "competing", "unrelated")
        controls = index(imposed[w], "relation person arm identity",
                         [(*k, a, m) for k, a, m in product(cases, arms, modes)])
        hits = {}
        for m, a in product(modes, arms):
            rows = [controls[rel, s, a, m] for rel, s in cases]
            check(all(x["gold"] == items[x["relation"], x["person"], "teaching", a]["gold"]
                      and (m != "correct" or x["gold"] == x["conditional"]) for x in rows), "Control truth")
            hits[m, a] = sum(gate(x["draws"]) == x["gold"] for x in rows)
            result.row("imposed", world=w, arm=a, identity=m, requests=80, correct=hits[m, a],
                       conditional=sum(gate(x["draws"]) == x["conditional"] for x in rows))
        if len(arms) == 2:
            diff = hits["correct", "worked"]-hits["correct", "separate"]
            result.add("imposed.correct", w, 100*diff/80)
            result.add("imposed.free_minus_imposed", w, 100*(rw-rs-diff)/80)
    vals = result.series["worked.worked_gap"]
    result.counts["worked.atomic_ahead"] = (sum(x < 0 for x in vals.values()), len(vals))
