"""Paired effects on aligned questions, including exact joint events."""
from collections import Counter, defaultdict
from itertools import product

from analysis import GRAPHS, check, graph, groups, index
from experiment.oracle import answer
from experiment.pool import candidate_pool, depth3_panel, fixed_panel
from experiment.relations import DEPTH2, DERIVED, SHORTCUT_PREFIX, object_type


def resolutions(g):
    return {kind: set(names) | {"-"} for kind, names in g.names_by_type().items()}


def selected(rows, w):
    g = graph(w)
    keys = index(rows, "relation person")
    check(list(keys) == candidate_pool(g, w, 1, 3000), "Unexpected pool order")
    roster = {}
    allowed = resolutions(g)
    for i, (k, row) in enumerate(keys.items()):
        check(int(row["position"]) == i, "Bad scan order")
        first, last = DERIVED[k[0]]
        for stage in ("prior", "scan"):
            x, y = row[stage+"_first"], row[stage+"_end"]
            if stage == "scan" and i >= 1000:
                check(x == y == "NA", "Unexpected scan")
            else:
                check(x in allowed[object_type(first)] and y in allowed[object_type(last)]
                      and (x != "-" or y == "-"), "Invalid pre-update path")
        if row["scan_end"] not in ("-", "NA") and len(roster) < 800:
            roster[k] = row["scan_end"]
        check(row["substituted"] == (answer(g, *k) if k in roster else "NA"), "Substitution order")
    check(len(roster) == 800, "Incomplete roster")
    return keys, roster


def paired(model, w, main, result):
    """Scores and conditional loss frequencies on the same pre-update support."""
    cells = Counter()
    strata = defaultdict(Counter)
    for row in main:
        i, j = (row[arm+"_direct"].count("1") for arm in ("reh", "con"))
        a, b = row["reh_chain_ok"], row["con_chain_ok"]
        cells[i, a, j, b] += 1
        for group in ("all", i, row["relation"], ("world", row["world"])):
            strata[group, j > i][a, b] += 1
    for i, a, j, b in product(range(3), range(2), range(3), range(2)):
        result.row("paired_cells", model=model, world=w, reh_direct=i, reh_end=a,
                   con_direct=j, con_end=b, keys=cells[i, a, j, b])
    for group, improved in product(("all", 0, 1, 2, *DEPTH2), (True, False)):
        s = strata[group, improved]
        n = s.total()
        risk = s[1, 0] + s[1, 1]
        result.row("loss_rates", model=model, world=w, stratum=group, direct_gain=int(improved),
                   keys=n, reh_correct=risk, losses=s[1, 0],
                   loss_rate=s[1, 0]/n if n else "NA",
                   loss_given_reh_correct=s[1, 0]/risk if risk else "NA")
    gain, other = strata["all", True], strata["all", False]
    losses = gain[1, 0] + other[1, 0]
    gains = gain[0, 1] + other[0, 1]
    n = len(main)
    change = Counter(j-i for i, a, j, b in cells.elements())
    # Keep each world's margins fixed even in the descriptive pooled rows.
    expected = expected_right = 0
    for seed in sorted({row["world"] for row in main}):
        yes, no = (strata[("world", seed), flag] for flag in (True, False))
        loss = yes[1, 0] + no[1, 0]
        expected += loss * yes.total() / (yes.total() + no.total())
        if loss:
            expected_right += loss * (yes[1, 0]+yes[1, 1]) / (loss+yes[1, 1]+no[1, 1])
    result.row("paired", model=model, world=w, keys=n, direct_gain=gain.total(),
               direct_loss=change[-2]+change[-1], direct_same=change[0],
               chain_loss=losses, chain_gain=gains, gain_and_loss=gain[1, 0],
               gain_and_both_right=gain[1, 1], gain_and_chain_gain=gain[0, 1],
               gain_and_both_wrong=gain[0, 0], zero_to_two=change[2],
               strict_lost=cells[0, 1, 2, 0], strict_retained=cells[0, 1, 2, 1],
               direct_delta_pp=50*sum(x*k for x, k in change.items())/n,
               chain_delta_pp=100*(gains-losses)/n,
               expected_overlap=expected, expected_given_reh_correct=expected_right)


def joint(model, w, main, result):
    cells = Counter((x["reh_direct"], x["reh_chain_ok"], x["con_direct"], x["con_chain_ok"])
                    for x in main)
    for (r, a, c, b), n in sorted(cells.items()):
        result.row("joint", model=model, world=w, reh_forms=r, reh_end=a, con_forms=c, con_end=b, keys=n)
    B = sum(r == "00" and a for r, a, c, b in cells.elements())
    sets = []
    for label in ("C", "D", "union"):
        margin = both = 0
        for (r, a, c, b), count in cells.items():
            if c == "11" and (label == "union" or b == int(label == "D")):
                margin += count
                if r == "00" and a:
                    both += count
        lower, upper = max(0, B+margin-len(main)), min(B, margin)
        check(lower <= both <= upper, "Joint support")
        sets.append(both)
        result.row("intersections", model=model, world=w, event=label, keys=len(main),
                   B=B, margin=margin, lower=lower, observed=both, upper=upper)
    check(sum(sets[:2]) == sets[2], "Overlapping joint categories")


def access(folder, result):
    pools = groups(folder, "keys", "model world", GRAPHS)
    pooled = defaultdict(list)
    for model, w in GRAPHS:
        g = graph(w)
        allowed = resolutions(g)
        keys, roster = selected(pools[model, w], w)
        panel = set(fixed_panel(g, w, 500))
        arms = (["start"] if model == "Qwen" else []) + ["reh", "con", "truth"]
        samples = {k: [] for k in ("all_prior", "selected_true", "twice", "outside", "main", "full")}
        for (r, s), row in keys.items():
            k = r, s
            gold = answer(g, r, s)
            first = answer(g, DERIVED[r][0], s)
            if model == "OLMo":
                check(row["start_direct"] == row["start_chain"] == "NA", "Unexpected wake-only arm")
            for a in arms:
                check(row[a+"_direct"] in ("00", "01", "10", "11"), "Missing direct form")
                ending = row[a+"_chain"]
                check(ending in allowed[object_type(r)] if k in panel else ending == "NA", "Panel mismatch")
                row[a+"_chain_ok"] = int(row[a+"_chain"] == gold)
            if k in panel:
                samples["full"].append(row)
            if roster.get(k) == gold:
                samples["selected_true"].append(row)
            if row["prior_end"] == gold:
                samples["all_prior"].append(row)
                if k not in roster:
                    samples["outside"].append(row)
                elif first == row["prior_first"] == row["scan_first"] and roster[k] == gold:
                    samples["twice"].append(row)
                    if k in panel:
                        samples["main"].append(row)
        joint(model, w, samples["main"], result)
        paired(model, w, samples["main"], result)
        pooled[model].extend(samples["main"])
        prefix = "access."+model+"."
        for name, items in samples.items():
            n = len(items)
            direct = {a: sum(x[a+"_direct"].count("1") for x in items) for a in arms}
            chain = {a: sum(x[a+"_chain_ok"] for x in items) for a in arms}
            for a in arms:
                result.row("populations", model=model, world=w, sample=name, policy=a, keys=n,
                           direct=direct[a], chain=chain[a] if name in ("main", "full") else "NA")
            gain = 100*(direct["con"]-direct["reh"])/(2*n)
            if name != "full":
                result.add(prefix+("direct" if name == "main" else name), w, gain)
            if name in ("main", "full"):
                gap = 100*(chain["con"]-chain["reh"])/n
                result.add(prefix+("chain" if name == "main" else "full"), w, gap)
                if name == "main":
                    result.add(prefix+"interaction", w, gain-gap)
                elif "start" in arms:
                    result.add(prefix+"vs_start", w, 100*(chain["con"]-chain["start"])/n)
    for model, items in pooled.items():
        paired(model, "pooled", items, result)


def substitution(folder, result):
    pools = groups(folder, "keys", "model world", GRAPHS)
    errors = groups(folder, "errors", "model world", GRAPHS)
    dependent = groups(folder, "dependent", "model world", GRAPHS)
    for model, w in GRAPHS:
        g = graph(w)
        keys, roster = selected(pools[model, w], w)
        wrong = {k for k, v in roster.items() if v != answer(g, *k)}
        forms = index(errors[model, w], "relation person", wrong)
        for stage, suffix in (("immediate", ""), ("next", "_next")):
            totals = {}
            for arm in ("con", "truth"):
                codes = [x[arm+suffix] for x in forms.values()]
                check(all(len(x) == 2 and set(x) <= set("CRX") for x in codes), "Bad direct scores")
                if not suffix:
                    check(all(x[arm].replace("C", "1").replace("X", "0").replace("R", "0")
                              == keys[k][arm+"_direct"] for k, x in forms.items()), "Direct mismatch")
                totals[arm+"_right"] = sum(x.count("C") for x in codes)
                totals[arm+"_copy"] = sum(x.count("R") for x in codes)
            result.row("persistence", model=model, world=w, stage=stage, forms=2*len(wrong), **totals)
            for metric in ("right", "copy"):
                delta = totals["truth_"+metric]-totals["con_"+metric]
                result.add(f"substitution.{model}.{stage}_{metric}", w, 100*delta/(2*len(wrong)))
        panel = [(r, s) for r, s in depth3_panel(g, w) if (SHORTCUT_PREFIX[r], s) in roster]
        records = index(dependent[model, w], "relation person", panel)
        fixed = [row for (r, s), row in records.items() if (SHORTCUT_PREFIX[r], s) in wrong]
        counts = {}
        deltas = []
        prefix = "substitution."+model+"."
        for route in ("regen", "atomic"):
            for arm in ("ordinary", "true"):
                k = route+"_"+arm
                check(all(x[k] in ("0", "1") for x in records.values()), "Invalid dependent score")
                counts[k] = sum(int(x[k]) for x in fixed)
            gain = 100*(counts[route+"_true"]-counts[route+"_ordinary"])/len(fixed)
            result.add(prefix+route, w, gain)
            deltas.append(gain)
        result.add(prefix+"interaction", w, deltas[0]-deltas[1])
        result.row("substitution", model=model, world=w, labels=len(roster), wrong=len(wrong),
                   dependent=len(fixed), **counts)
