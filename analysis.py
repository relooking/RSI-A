"""Shared file, voting and paired estimation rules."""
import csv
from collections import Counter, defaultdict
from functools import lru_cache
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from experiment.world import build_world

ROOT = Path(__file__).resolve().parent
MODELS = {"Qwen": 10, "OLMo": 3}
GRAPHS = [(m, w) for m, n in MODELS.items() for w in range(10, 10+n)]
PRACTICE = [64200, 64201, 64203, 64204, 64205, 64208, 64210]
T = {3: 4.30265273, 7: 2.44691185, 8: 2.36462425, 10: 2.26215716}
graph = lru_cache(None)(build_world)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def groups(folder, name, fields, expected):
    by_key = defaultdict(list)
    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        cols = reader.fieldnames or []
        check(len(set(cols)) == len(cols), f"Duplicate field in {name}")
        for n, row in enumerate(reader, 2):
            check(None not in row and all(row.values()), f"Malformed {name} row {n}")
            row["world"] = int(row["world"])
            key = tuple(row[f] for f in fields.split())
            by_key[key[0] if len(key) == 1 else key].append(row)
    check(set(by_key) == set(expected), f"Unpaired histories in {name}")
    return by_key


def index(rows, fields, expected=None):
    records = {tuple(x[k] for k in fields.split()): x for x in rows}
    check(len(records) == len(rows), f"Duplicate {fields}")
    if expected is not None:
        check(records.keys() == set(expected), f"Wrong support for {fields}")
    return records


def vote(answers):
    check(len(answers) in (8, 64), "Wrong draw count")
    for value, n in Counter(answers).items():
        if value not in ("-", "*") and n*4 >= len(answers)*3:
            return value
    return "-"


def outcome(value, gold):
    return "X" if value == "-" else "C" if value == gold else "F"


def unit_for(name):
    if name.startswith("criterion"):
        return "updates"
    return "loss" if ".loss" in name else "pp"


def summarize(values):
    xs = list(values)
    m = mean(xs)
    half = T[len(xs)] * stdev(xs) / sqrt(len(xs))
    return m, m-half, m+half


class Results:
    def __init__(self):
        self.series = defaultdict(dict)
        self.counts = {}
        self.tables = {}

    def add(self, name, world, value):
        check(world not in self.series[name], "Repeated world in " + name)
        self.series[name][world] = value

    def row(self, table, **values):
        rows = self.tables.setdefault(table, [])
        check(not rows or rows[0].keys() == values.keys(), "Schema change in " + table)
        rows.append(values)

    def export(self, out):
        out.mkdir(exist_ok=True, parents=True)
        tables = {**self.tables, "estimates": [], "by_world": [], "counts": []}
        for name, vals in sorted(self.series.items()):
            unit = unit_for(name)
            m, lo, hi = summarize(vals.values())
            tables["estimates"].append(dict(contrast=name, unit=unit, worlds=len(vals),
                                            mean=f"{m:.8f}", lower95=f"{lo:.8f}", upper95=f"{hi:.8f}"))
            for w, v in sorted(vals.items()):
                tables["by_world"].append(dict(contrast=name, world=w, difference=f"{v:.8f}"))
        for k, (a, b) in sorted(self.counts.items()):
            tables["counts"].append(dict(comparison=k, worlds_matching=a, worlds_observed=b))
        for name, rows in tables.items():
            if rows:
                with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(rows)
