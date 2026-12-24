"""Re-score the local studies and calculate paired contrasts."""
import argparse
import hashlib
from pathlib import Path

from access import access, substitution
from analysis import ROOT, Results, check, summarize, unit_for
from lessons import lessons
from practice import practice
from teaching import teaching

STUDIES = {f.__name__: f for f in (practice, access, teaching, substitution, lessons)}


def calculate(folder=ROOT / "data", study=None):
    # A plausible identity or an exchanged treatment column can pass structural checks.
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if name.startswith("data/"):
            path = folder / Path(name).name
            check(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                  "Missing or changed input: " + name)
    results = Results()
    for name, run in STUDIES.items():
        if study is None or name == study:
            run(folder, results)
    return results


def build(out, results):
    check(not out.is_symlink(), "Linked output directory")
    out = out.resolve()
    data = (ROOT / "data").resolve()
    check(out != data and data not in out.parents, "Choose an output outside data/")
    check(not out.exists() or all(not p.is_symlink() and
          (not p.is_file() or p.stat().st_nlink == 1) for p in out.iterdir()), "Linked output")
    results.export(out)
    from figure import figures
    figures(out, results.series)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, help="Write CSVs and applicable SVGs")
    cli.add_argument("--study", choices=STUDIES)
    args = cli.parse_args()
    results = calculate(study=args.study)
    for name, vals in sorted(results.series.items()):
        m, lo, hi = summarize(vals.values())
        unit = unit_for(name)
        print(f"{name:37} {m:9.4f} [{lo:9.4f}, {hi:9.4f}] {unit}   n={len(vals)}")
    for name, (a, b) in sorted(results.counts.items()):
        print(f"{name:37} {a}/{b}")
    if args.out:
        build(args.out, results)
