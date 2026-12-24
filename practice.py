"""Truth-blind selection, eligibility, physical copies and roster replays."""
from collections import Counter
from itertools import product
from math import comb
from statistics import mean, stdev

from analysis import PRACTICE, check, graph, groups, index, outcome, vote
from experiment.assignment import FORMS, assign
from experiment.oracle import answer
from experiment.pool import candidate_pool
from experiment.relations import DERIVED, SHORTCUT_PREFIX

REQUESTS = {"mentor_birth_country": "born_in", "mentor_work_city": "works_at"}
ROUTES = {"shortcut": "regen", "atomic": "atomic"}
SAMPLES = ("primary", "repeat", "late")
STATES = ("pre", "fork0", "fork1")


def paths(row, size, atomic=True):
    draws = [s.split(".") for s in row["draws"].split()]
    types = {"works_at": "O", "mentor": "P", "born_in": "C", "located_in": "K",
             "headquartered_in": "C"}
    expected = [types[x] for x in DERIVED[row["relation"]]]
    if not atomic:
        expected = expected[-2:]
    check(len(draws) == size, "Incorrect trajectory count")
    for draw in draws:
        check(len(draw) == len(expected), "Wrong path length")
        stopped = False
        for value, kind in zip(draw, expected):
            if value == "-":
                stopped = True
            else:
                check(not stopped and value[0] == kind and value[1:].isdigit()
                      and int(value[1:]) < dict(P=800, C=45, K=15, O=90)[kind], "Invalid hop")
    return draws


def selection(folder, result):
    inputs = groups(folder, "selection", "world", PRACTICE)
    rosters = {}
    for w in PRACTICE:
        g = graph(w)
        roster = rosters[w] = {}
        counts = Counter()
        for i, (row, key) in enumerate(zip(inputs[w], candidate_pool(g, w, 1, 1500))):
            check((row["relation"], row["person"]) == key and int(row["position"]) == i,
                  "Selection order mismatch")
            draws = paths(row, 8)
            voted = vote([y for x, y in draws])
            taken = voted != "-" and len(roster) < 800
            if taken:
                roster[key] = voted
            dose = int(row["dose"])
            check(6 <= dose <= 12 if taken else dose == 0, "Invalid teaching dose")
            first = answer(g, DERIVED[key[0]][0], key[1])
            truth = answer(g, *key)
            valid = draws.count([first, truth])
            hit = row["greedy"] == truth
            correct = voted == truth
            counts.update(queries=1, trajectories=8, passed=int(voted != "-"), true_pass=correct,
                          selected=taken, true_selected=taken and correct, exposures=dose,
                          prior_hit=taken and correct and hit, witness=taken and correct and valid > 0,
                          fewer_six=taken and correct and valid < 6, misses=not hit,
                          sampled_miss=not hit and any(y == truth for x, y in draws),
                          valid_miss=not hit and valid > 0, pass_miss=not hit and correct,
                          kept_miss=not hit and correct and taken,
                          witnessed_miss=not hit and correct and taken and valid > 0)
        check(len(inputs[w]) == 1500 and len(roster) == 800 and counts["exposures"] == 8000, "A3 budget")
        result.row("funnel", world=w, **counts)
    return rosters


def qualify(folder, result, rosters):
    worlds = range(64200, 64212)
    lengths = groups(folder, "lengths", "world", worlds)
    screen = groups(folder, "screen", "world", worlds)
    passed = {}
    for w in worlds:
        g = graph(w)
        sizes = index(lengths[w], "person", [(s,) for s in g.people[1:]])
        lens = {(s, rel): int(sizes[s,][k]) for s in g.people[1:]
                for rel, k in zip(FORMS, ("birth", "work"))}
        check(min(lens.values()) > 0, "Missing length")
        pairs, cycles = assign(g, lens, w+200000)
        slots = {key: (i, j) for i, pair in enumerate(pairs) for j, key in enumerate(pair)}
        records = index(screen[w], "person relation", product(cycles, REQUESTS))
        qualified = {}
        n = Counter()
        for (person, rel), row in records.items():
            own = REQUESTS[rel]
            check(tuple(int(row[f]) for f in ("cycle", "position", "slot", "comp_fork"))
                  == cycles[person] + slots[person, own], "Assignment mismatch")
            prefix = SHORTCUT_PREFIX[rel]
            check((row["own"], row["prefix"], row["gold"]) ==
                  tuple(answer(g, k, person) for k in (own, prefix, rel)), "Truth mismatch")
            stored = row["stored"]
            if w in rosters:
                check(stored == rosters[w].get((prefix, person), "-"), "Ledger mismatch")
            hits = row["pre_first"].split(".")
            check(len(hits) == 8, "Missing pre-update draws")
            if stored == "-":
                reason = "no_record"
            elif stored != row["prefix"]:
                reason = "erroneous_record"
            elif row["own"] in ("-", stored):
                reason = "own_missing_or_same"
            elif hits.count(stored) < 5:
                reason = "fewer_than_five"
            else:
                reason = "qualified"
                qualified[person, rel] = row
                n[rel] += 1
            check(reason == row["reason"] and (int(row["priority"]) > 0) == (reason == "qualified"),
                  "Eligibility mismatch")
        check(sorted(int(x["priority"]) for x in qualified.values()) == list(range(1, len(qualified)+1)),
              "Bad priority")
        birth, work = [n[k] for k in REQUESTS]
        ok = min(birth, work) >= 12
        if ok:
            passed[w] = qualified
        result.row("eligibility", world=w, assigned=len(records), birth=birth, work=work,
                   people=len({s for s, rel in qualified}), observed=int(ok),
                   disposition="paired" if ok else "birth_below_12")
    check(list(passed) == PRACTICE and sum(map(len, passed.values())) == 323, "Wrong cohort")
    return passed


def sub8(n):
    return sum(comb(n, k)*comb(64-n, 8-k) for k in (6, 7, 8)) / comb(64, 8)


def compare(cells, cohort, w, sample, result):
    n = len(cohort)
    totals = Counter()
    rosters = {}
    any_regen = atomic_correct = 0
    for state, route in product(STATES, ROUTES):
        admitted = []
        available = 0
        rates = Counter()
        false_one = false_eight = 0
        for (s, rel), req in cohort.items():
            row = cells[sample, state, route, s, rel]
            role = "pre" if state == "pre" else (
                "competing" if state == "fork"+req["comp_fork"] else "matched")
            draws = paths(row, 64 if sample == "late" else 8, route == "atomic")
            if sample == "primary" and state == "pre" and route == "shortcut":
                check([x[0] for x in draws] == req["pre_first"].split("."), "Pretest mismatch")
            y = [x[-1] for x in draws]
            label = vote(y)
            gold = req["gold"]
            status = outcome(label, gold)
            check((row["role"], row["gold"], row["admitted"], row["status"]) ==
                  (role, gold, label, status), "Invalid arm or vote")
            available += gold in y
            totals[route, role, status] += 1
            if sample == "late":
                wrong = [v for k, v in Counter(y).items() if k not in ("-", gold)]
                false_one += sum(wrong)/64
                false_eight += sum(map(sub8, wrong))
                rates[role, "n"] += 1
                rates[role, "one"] += sum(wrong)/64
                rates[role, "eight"] += sum(map(sub8, wrong))
                rates[role, "full"] += int(status == "F")
            if sample == "late" and state != "pre":
                if route == "shortcut":
                    any_regen += gold in y
                else:
                    atomic_correct += status == "C"
            if status != "X":
                admitted.append((int(req["priority"]), role, status, label))
        if state == "pre":
            continue
        if sample == "late":
            for role in ("competing", "matched"):
                for k in ("n", "one", "eight", "full"):
                    totals[route, role, k] += rates[role, k]
        admitted.sort()
        capped = admitted[:n//4]
        rosters[state, route] = {i: label for i, role, status, label in capped}
        for i, role, status, label in capped:
            totals[route, role, "q"+status] += 1
        result.row("rosters", world=w, panel=sample, state=state, route=route, eligible=n,
                   any_correct=available, slots=len(admitted), wrong=sum(x[2]=="F" for x in admitted),
                   quarter=len(capped), quarter_wrong=sum(x[2]=="F" for x in capped),
                   priorities=" ".join(str(x[0]) for x in capped))
        if sample == "late":
            result.row("availability", world=w, state=state, route=route, requests=n,
                       any_correct=available, false_one=f"{false_one/n:.9f}",
                       false_six_of_eight=f"{false_eight/n:.9f}",
                       false_48=sum(x[2]=="F" for x in admitted)/n)
    if sample == "late":
        result.add("practice.late.availability_gap", w, 100*(atomic_correct-any_regen)/(2*n))
    for state in STATES[1:]:
        r, a = (rosters[state, k] for k in ROUTES)
        shared = r.keys() & a.keys()
        result.row("overlap", world=w, panel=sample, state=state, shared=len(shared),
                   changed=sum(r[i] != a[i] for i in shared))
    values = {}
    effects = {}
    for route, short in ROUTES.items():
        for role, suffix in (("competing", "comp"), ("matched", "match"), ("pre", "pre")):
            for status, key in zip("CFX", ("correct", "false", "abstain")):
                values[f"{short}_{suffix}_{key}"] = totals[route, role, status]
            values[f"{short}_{suffix}_quarter_false"] = totals[route, role, "qF"] if suffix != "pre" else "NA"
        if sample == "late":
            for role in ("competing", "matched"):
                check(totals[route, role, "n"] == n, "Unpaired diagnostic")
                result.row("sampling", world=w, route=route, role=role, requests=n,
                           **{k: totals[route, role, k]/n for k in ("one", "eight", "full")})
        for status in ("F", "C", "X", "qF"):
            effects[short, status] = totals[route, "competing", status]-totals[route, "matched", status]
        result.add(f"practice.{sample}.{short}", w, 100*effects[short, "F"]/n)
    for status, label in zip(("F", "C", "X", "qF"), ("interaction", "correct", "abstain", "quarter")):
        v = effects["regen", status]-effects["atomic", status]
        result.add(f"practice.{sample}.{label}", w, 100*v/n)
        values[label] = v
    result.add(f"practice.{sample}.cap_change", w, 100*(values["quarter"]-values["interaction"])/n)
    result.row("practice", sample=sample, world=w, requests=n, **values)


def practice(folder, result):
    cohorts = qualify(folder, result, selection(folder, result))
    primary = groups(folder, "votes", "world", PRACTICE)
    late = groups(folder, "later", "world", PRACTICE)
    for w, cohort in cohorts.items():
        for rows, samples in ((primary[w], SAMPLES[:2]), (late[w], SAMPLES[2:])):
            expected = [(p, f, r, *k) for p, f, r, k in product(samples, STATES, ROUTES, cohort)]
            cells = index(rows, "panel state route person relation", expected)
            for panel in samples:
                compare(cells, cohort, w, panel, result)
    xs = list(result.series["practice.primary.interaction"].values())
    positive = sum(x > 0 for x in xs)
    tail = sum(comb(len(xs), k) for k in range(positive, len(xs)+1))/2**len(xs)
    lower = mean(xs) - 1.94318028*stdev(xs)/len(xs)**0.5  # one-sided 95%, six df
    result.row("direction", assigned=12, paired=len(xs), positive=positive, sign_p=tail,
               lower95_pp=lower, passes=int(len(xs) >= 6 and lower > 0 and tail <= .05))
    for panel in SAMPLES:
        paired = [r for r in result.tables["practice"] if r["sample"] == panel]
        for metric in ("interaction", "quarter"):
            vals = result.series[f"practice.{panel}.{metric}"]
            for w in PRACTICE:
                result.row("sensitivity", panel=panel, metric=metric, omitted=w,
                           mean_pp=mean(x for k, x in vals.items() if k != w))
            result.row("sensitivity", panel=panel, metric=metric, omitted="pooled_requests",
                       mean_pp=100*sum(x[metric] for x in paired)/sum(x["requests"] for x in paired))
