"""Common copy probes and the separate second factual wake."""
from itertools import product
from math import isfinite

from analysis import GRAPHS, MODELS, check, groups, index


def lessons(folder, result):
    inputs = groups(folder, "lessons", "model world", GRAPHS)
    rounds = groups(folder, "rounds", "model world", GRAPHS)
    next_wake = groups(folder, "continuation", "model world", GRAPHS)
    for model, w in GRAPHS:
        arms = [f"A{i}" for i in range(int(model == "OLMo"), 7)]
        pairs = list(product("123", arms))
        probes = index(inputs[model, w], "round policy", [("0", "base"), *pairs])
        scores = index(rounds[model, w], "round policy", pairs)
        for (r, a), row in probes.items():
            first = None if row["first"] == "NA" else int(row["first"])
            final = int(row["final"])
            check(first in range(10, 101, 10) or (first is None and final < 180), "Off-grid timing")
            check(0 <= final <= 200 and isfinite(float(row["loss"])), "Bad probe endpoint")
            check(first != 100 or final >= 180, "Impossible final crossing")
            if r == "0":
                curve = list(map(int, row["curve"].split()))
                check(len(curve) == 10 and all(0 <= x <= 200 for x in curve)
                      and final == curve[-1] and first == next(
                          (10*i for i, n in enumerate(curve, 1) if n >= 180), None), "Bad base crossing")
            else:
                check(row["curve"] == "NA", "Unrecorded trajectory")
                check(0 <= int(scores[r, a]["chain"]) <= 500, "Bad panel count")
                check(-1 <= float(scores[r, a]["net"]) <= 1, "Invalid net knowledge")
            result.row("crossings", model=model, world=w, round=r, policy=a, first=row["first"],
                       censored=int(first is None), correct_at_100=final, mean_loss=row["loss"])
        for r in "123":
            con, reh = probes[r, "A2"], probes[r, "A1"]
            check("NA" not in (con["first"], reh["first"]), "Censored pair requires separate analysis")
            result.add(f"criterion.{model}.round{r}", w, int(con["first"])-int(reh["first"]))
            if r == "1":
                truth = probes[r, "A6"]["first"]
                check(truth != "NA", "Censored substitution pair")
                result.add(f"criterion.{model}.truth", w, int(truth)-int(con["first"]))
            result.add(f"lesson.{model}.loss{r}", w, float(con["loss"])-float(reh["loss"]))
            if r != "1":
                result.add(f"chain.{model}.round{r}", w,
                           (int(scores[r, "A2"]["chain"])-int(scores[r, "A1"]["chain"]))/5)
        nk = {a: float(scores["3", a]["net"]) for a in arms}
        result.add(f"net.{model}.best", w, 100*(max(nk[a] for a in ("A2", "A3", "A4"))-nk["A1"]))
        result.add(f"net.{model}.fixed", w, 100*(nk["A2"]-nk["A1"]))
        fresh = index(next_wake[model, w], "policy", [(a,) for a in ("A1", "A2", "A6")])
        check(all(int(x["forms"]) == 3600 and 0 <= int(x["correct"]) <= 3600 for x in fresh.values()),
              "Wrong continuation support")
        result.add(f"continuation.{model}.fresh", w,
                   (int(fresh["A6",]["correct"])-int(fresh["A2",]["correct"]))/36)
    for model, n in MODELS.items():
        for r in "123":
            key = f"criterion.{model}.round{r}"
            result.counts[key+".ties"] = (sum(x == 0 for x in result.series[key].values()), n)
        vals = result.series[f"net.{model}.best"]
        result.counts[f"net.{model}.at_least_ten"] = (sum(x >= 10 for x in vals.values()), n)
