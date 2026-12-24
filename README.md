# Do Better Answers Make Better Learners?

**Testing a Path to Recursive Self-Improvement in Language Models**  
Lilian Xu (first and corresponding author) and Bertrand Hassani  
Quant AI Lab, Paris, France · Provisional manuscript

**When a model studies its own answers, which gains carry over to the next round?** A model might answer a question more easily, choose better examples to study, or learn more from the same instruction. Each possibility calls for a different test.

![RQ1 tests direct answers and reconstruction. RQ2 tests which answers become proposed lessons. RQ3 separately tests recipient performance and subsequent learning. Training on the 4B selections and improving the next round of lessons remain open questions.](docs/rsi-cycle.svg)

**What would make this recursive?** One possibility is that the updated learner produces lessons that help the next learner more than its earlier lessons did. A useful test would give earlier and later lessons to identical copies of a recipient under the same training budget, then evaluate the lessons those recipients produce in turn.

We tested parts of this path separately in synthetic worlds. The smaller models in RQ3 never trained on the post-practice Qwen3-4B selections in RQ2.

| Question | Main comparison | What we observed |
|---|---|---|
| **RQ1 · Access** | Study selected conclusions or rehearse facts for the same number of updates. | On taught questions solved twice beforehand, studying conclusions improved direct answers. Rehearsal gave more correct step-by-step endings. |
| **RQ2 · Supervision** | Practice a competing true fact or a matched one. Compare two ways of obtaining a premise. | False admissions rose by 18.86 percentage points with direct generation and 1.22 with reconstruction. The difference was **17.64 points** across seven qualifying worlds. |
| **RQ3 · Learning** | Correct teaching labels in one test. In another, give learners with different histories the same 200 new facts. | Corrections helped some dependent answers. After one round, consolidation and rehearsal reached 90% recall at the **same recorded check** in every pair. Checks were ten updates apart. |

## Reproduce the results offline

From this directory, run the shortest study with CPython 3.11 or 3.12.

```sh
python reproduce.py --study lessons
```

This prints paired estimates and world counts, including the first observed threshold ties. The CPU analysis needs only the standard library. It starts from scored answers, resolved synthetic identities and recorded summaries. It cannot regenerate historical models or parse the original responses.

```sh
python reproduce.py --study access --out build/access
python reproduce.py --study practice
python reproduce.py --out build
python -m unittest -v
python figure.py
```

Use the first command for the same-question analysis. The third rebuilds every CSV and both figures. Omit `--out` to print estimates alone. The tests compare the rebuilt files with the references and check file integrity. The last command refreshes both SVGs in `results/`. Use a fresh directory per build, including each partial run.

| Where | What to look for |
|---|---|
| [Result index](RESULTS.csv) | One command, input list, definition and output paths per result |
| `data/` · [Data dictionary](DATA.md) | Fifteen normalized tables, their keys and missing-value conventions |
| `results/` | [Equal-world estimates and intervals](results/estimates.csv), [world contrasts](results/by_world.csv), [world counts](results/counts.csv) and detailed tables below |
| [Analysis entry point](reproduce.py) · [Methods](METHODS.md) | Study selectors, denominators, treatment assignments and evaluation procedures |
| [Experimental components](experiment/recipe.py) | Optional first-round reconstruction with substitute names and local resources. Historical teaching banks and schedules remain authoritative. |

Worlds are the units for paired comparisons. Percentage-point differences (pp) weight worlds equally. Pooled counts describe questions. The two small models share graph seeds 10–12. Each model is summarized separately.

## RQ1. What changes when models study conclusions they can already derive?

Qwen3-0.6B-Base (10 worlds) and OLMo-2-0425-1B (3 worlds) first learned individual facts. Two branches then spent the same number of updates on factual rehearsal or consolidation with generated conclusions. We compared two direct wordings and one greedy two-hop ending per question. The main panel requires selection for training and two correct pre-update paths on a fixed evaluation panel.

| Consolidation minus rehearsal | Qwen | OLMo |
|---|---:|---:|
| Direct accuracy on selected questions | +88.52 pp | +79.47 pp |
| Chain ending on those questions | −14.94 pp | −8.60 pp |
| Chain ending across all 500 panel questions per world | −17.96 pp | −12.20 pp |
| Direct accuracy on earlier successes outside the teaching list | +3.57 pp | +3.44 pp |

Against its own wake-only baseline, Qwen consolidation **improved** full-panel chain accuracy by 12.66 pp. OLMo has no recorded wake-only comparison.

![Direct and chain accuracy changes in each small-model world](results/access.svg)

### Which changes happened on the same questions?

A direct gain means one or two additional correct wordings under consolidation. The four arrowed outcomes partition those gains by the final answer under both policies. An incomplete chain counts as incorrect.

| Paired questions, pooled within model | Qwen | OLMo |
|---|---:|---:|
| Eligible | 1,416 | 601 |
| **Direct gain** | **1,348** | **585** |
| ↳ Correct ending under both | 1,073 | 489 |
| ↳ Correct only under rehearsal (loss) | 230 | 68 |
| ↳ Correct only under consolidation (gain) | 32 | 19 |
| ↳ Incorrect under both | 13 | 9 |
| Same direct score | 68 | 16 |
| Lower direct score | 0 | 0 |
| All chain losses / gains | 246 / 34 | 71 / 19 |

Both direct gains and worse endings occurred together in every world. Yet direct gains covered **95.2% and 97.3%** of these questions. With the same within-world frequencies and no preferential overlap, about 234 and 69 losses would coincide with a gain. We observed 230 and 68. The overlap alone gives little evidence that direct gains made reconstruction failures more likely. The [conditional comparisons](results/loss_rates.csv) have very few questions without a gain.

A narrower question starts with zero correct wordings and a correct rehearsal ending, then requires two correct wordings under consolidation. Of 1,115 such Qwen questions, 913 retained a correct ending and 202 lost it. Of 355 OLMo questions, 306 retained it and 49 lost it. An ending cannot identify the procedure that produced it.

[Ordered records](data/keys.csv) · [Population counts](results/populations.csv) · [Wording masks](results/joint.csv) · [All 36 score combinations](results/paired_cells.csv) · [World and pooled summaries](results/paired.csv) · [Strict intersections and bounds](results/intersections.csv)

## RQ2. How do reconstruction, composition and reuse affect self-generated supervision?

**Selection.** Qwen3-4B-Base generated eight trajectories for each of 10,500 queries in seven worlds. Of these queries, 8,030 passed a six-of-eight vote. Taking the first 800 passes per world gave 5,152 correct and 448 false labels. **5,148 of the 5,152** correct selections already had a correct ending on an earlier greedy attempt. This measures novelty relative to that procedure. The four greedy misses had a sampled path with both hops right. Four other correct selections lacked such a witness.

[Selection attempts and teaching doses](data/selection.csv) · [Selection funnel](results/funnel.csv)

**Worked teaching.** On the original wording, a worked example history gave 279 correct intermediate admissions versus 6 after separate teaching, out of 640 held cases per history. On a paraphrase both gave one. After later factual updates with worked versus separate rehearsal, regeneration gained 43.75 points and atomic reconstruction gained 1.72. The retrospective gain difference was **42.03 pp**. Atomic reconstruction still finished ahead in all eight worked-rehearsal worlds, 328 versus 295 correct. Imposing the right intermediate reduced the rehearsal gap to 3.39 points across seven available pairs. This control bypasses an upstream step and has a high ceiling.

[Teaching bank](data/bank.csv) · [Focal schedules](data/schedule.csv) · [Teaching and rehearsal draws](data/teaching.csv) · [Wording outcomes](results/wording.csv) · [Final scores](results/worked.csv) · [Imposed draws](data/imposed.csv) · [Imposed outcomes](results/imposed.csv)

### How a true fact can lead to a false lesson

Suppose a model practices the true statement *Nela works for Linden*. Later, we ask about her mentor. If the model supplies Nela’s employer in place of her mentor’s, even a perfect company directory will return the wrong city in this example.

![Nela’s mentor Ivo works for Rowan in City A. Nela works for Linden in City B. Six of eight attempts that agree on City B can admit the wrong answer.](docs/mentor-example.svg)

The Qwen3-4B-Base study paired competing and matched practice across two copies of each trained parent. Seven of twelve worlds passed both pre-update floors, giving 323 requests from 255 people. Regeneration supplied the composite intermediate directly. Atomic reconstruction first named the mentor. Both procedures then answered the final question. Six matching resolved endings out of eight were required for admission.

Competing minus matched practice increased false admissions by **18.86 pp** under regeneration and **1.22 pp** under atomic reconstruction. In world 64200 the interaction was `100 × [(36 − 24) − (3 − 4)] / 61 = +21.31 pp`. Abstentions remain in each denominator. A positive sign means the false-admission increase was larger under regeneration.

![Seven world effects with an equal-world mean of 17.64 points and paired 95% interval from 11.74 to 23.55](results/practice.svg)

The equal-world interaction was **+17.64 pp** [11.74, 23.55]. The pooled request estimate was 54/323 or 16.72 pp. Omitting one world at a time gave 16.42 to 19.10 pp. Repeated decoding on the same weights gave 15.99 pp. Both copies contain both exposures. Assignment effects can include spillovers across people.

[Rendered token counts](data/lengths.csv) · [Assignments and screening](data/screen.csv) · [Twelve-world disposition](results/eligibility.csv) · [Primary and repeat attempts](data/votes.csv) · [Vote counts](results/practice.csv) · [Directional test](results/direction.csv) · [Weighting and omissions](results/sensitivity.csv)

**Was the right answer available?** In the primary sample, 252 wrong answers passed the vote under competing practice and regeneration. In **244 of those 252 cases**, none of the eight attempts ended correctly. A stricter vote could reject the mistake. To find the truth, the model would have to look beyond those eight endings.

**Proposed supervision.** A retrospective quarter-capacity replay retained 123 wrong labels in 156 slots under regeneration and 28 in 156 under atomic reconstruction. The interaction per eligible request fell to **6.79 pp** [−0.72, 14.31]. An unrestricted vote admitted 447 wrong labels in 550 slots and 79 in 426 respectively. A separate 64-draw diagnostic examines whether a correct candidate ever appeared. No recipient outcome has been verified for these post-practice 4B rosters.

[Physical rosters](results/rosters.csv) · [Shared slots](results/overlap.csv) · [Later draws](data/later.csv) · [Candidate availability](results/availability.csv) · [Vote-size diagnostics](results/sampling.csv)

## RQ3. Did a recipient benefit, and did subsequent learning improve?

**Replacing generated labels before training.** On dependent questions whose ordinary premise was mislabeled, replacing targets with truth improved greedy regeneration by 72.77 pp in Qwen and 53.55 pp in OLMo. Atomic changes were −0.36 and −4.08 pp. The same 800 keys were accepted in the same order within each pair. The training streams could still differ.

[Dependent scores](data/dependent.csv) · [Substitution results](results/substitution.csv) · [Wrong-key forms](data/errors.csv) · [Error persistence](results/persistence.csv)

**Learning another lesson.** Disposable copies studied 200 facts. After the first round, consolidation and rehearsal tied on first observed 90% recall in 10/10 Qwen and 3/3 OLMo worlds. Checks were ten updates apart. With truth substitution versus generated labels (A6 minus A2), Qwen reached the threshold one update earlier on average [−5.06, 3.06] on the ten-update grid. Two worlds crossed earlier, seven tied and one crossed later. All three OLMo worlds tied. The grid and high final recall limit sensitivity. A separate continuation with 1,200 newly introduced facts showed a −0.14 pp endpoint difference in both families for truth substitution versus generated labels. Neither comparison establishes equivalent learning trajectories or a self-improvement cycle.

[Lesson measurements](data/lessons.csv) · [Crossings and censoring](results/crossings.csv) · [Round summaries](data/rounds.csv) · [New-fact endpoint](data/continuation.csv)

Run the two recipient analyses separately with `python reproduce.py --study substitution` and `python reproduce.py --study lessons`. The recipient and learning comparisons come from the small-model experiments. The 4B roster replay measures proposed labels only.

## How to cite

Lilian Xu and Bertrand Hassani. *Do Better Answers Make Better Learners? Testing a Path to Recursive Self-Improvement in Language Models.* Quant AI Lab, Paris, France. Provisional manuscript and accompanying analysis software. Include the version or checksum of the artifact you used.

[Citation metadata](CITATION.cff) · [File checksums](SHA256SUMS.txt)
