# Data dictionary

The 15 input CSVs contain normalized observations and summaries from completed synthetic experiments. They preserve normalized synthetic identities, scoring categories or measured numbers. They exclude raw text and training checkpoints. Ordinal IDs, lookup order, the joined error categories and compact encoding are derived fields. The eligibility, pool and probe code is a reconstructed specification checked against recorded supports. The scripted fixture in `test_experiment.py` is a demonstration only. No manuscript transcription or fixture contributes an observation.

These UTF-8 files have headers. Read form masks as strings so that leading zeros survive. Positions, slots, wording numbers and step indices in schedules start at zero. Scientific rounds, cycle IDs, ranking priorities and measured update numbers start at one, except the pretrained reference labeled round zero. A count of 0 is observed. `NA` marks unavailable or inapplicable measurements. Omitted combinations outside a study's support have no observation.

## Identities and scoring

Scope every join to study and world, and also model for the smaller models. The same number can identify related histories. It never makes them independent. The graph generator uses people P, organizations O, cities C and countries K with integer suffixes. The code follows mentor, born_in, works_at, headquartered_in and located_in links. L denotes a reserved lesson name. In teaching rows E denotes another resolved identity outside the first-round dictionary, coded consistently within that world. IDs have no meaning across worlds.

A space separates successive attempts, in recorded order. Dots separate the ordered hops of a single trajectory in `selection`, `votes` and `later`. The first dash within a typed trajectory marks an unresolved hop. Later dashes on that trajectory mark skipped steps. Unresolved covers parse failures and type rejection where the archive does not distinguish them. In the teaching files `-` indicates no resolution and `*` marks an unevaluated slot. No text is re-parsed. The vote considers only resolved identities, requiring 6/8 or 48/64 of **all** attempts. Ties, shortfalls and all unresolved lists abstain. Outcome C means admitted truth, F admitted falsehood and X abstention. There is one gold final per request.

## Truthful practice and preceding selection

| File | Rows | Grain and fields |
|---|---:|---|
| selection.csv | 10,500 | World × scan position. Relation and person identify a two-hop key. Greedy is the earlier endpoint. Draws are eight paths, each first answer then ending. Dose counts actual presentations across the accepted training stream, zero if unselected. |
| lengths.csv | 4,788 | World × mentor-bearing person, 399 per world. Birth and work are historical token lengths for the two possible truthful focal statements before EOS. Lengths precede name replacement. |
| screen.csv | 1,708 | World × assigned person × request relation. Cycle and position record the alternating allocation, slot the paired record number, comp_fork the copy with competing practice. Own is the subject's attribute, prefix the mentor's true attribute, stored the accepted ledger value, gold the downstream truth. Pre_first lists eight pre-update regeneration resolutions separated by dots. Reason is the first failed screen or qualified. Priority ranks qualified requests within world, 0 otherwise. |
| votes.csv | 3,876 | World × person × relation × panel × state × route. The two panels are primary and repeat. Each has 646 pre-update and 1,292 post-update cells, each with eight ordered draws. |
| later.csv | 1,938 | Same key, panel late, 64 trajectories per cell. This diagnostic uses separate draws on existing histories. |

The twelve assigned worlds each have 400 people and two potential requests per person. Exclude one person without a mentor and 399 minus the allocated count of unassigned people per world. Each allocated person contributes both relations. The stored-prefix check yields 991 missing records and 70 erroneous records. Another 179 requests miss five first-hop recoveries. Of 468 individually qualified requests, 323 belong to worlds passing the two relation floors. The five failed worlds have no paired outcomes. Their qualifying requests stay in the screening file.

For birth, the prefix is mentor_birth_city and the downstream question uses located_in. For work it is mentor_employer followed by headquartered_in. In `votes` and `later`, state is pre, fork0 or fork1. Role is pre, competing or matched. Route shortcut regenerates the prefix then finishes. Atomic first predicts the mentor and then that person's attribute before finishing. Gold, admitted and status are comparison fields checked against graph truth and recomputed votes. A dash in admitted means abstention. The paired support uses the same 143 birth and 180 work requests per route and role. Of 255 people, 68 contribute both requests. Fork 0 supplies 160 competing and 163 matched observations and fork 1 the reverse.

Selection has a separate vote over two-hop conclusions. A correct ending can follow a wrong first hop. A valid witness requires both hops correct in one trajectory. Only the first 800 admitted keys per world are taught. The later quarter roster applies to a different panel. Priority preserves the order of the original ascending SHA-256 digests of compact JSON arrays of world, canonical subject and relation with a trailing LF. It is fixed across routes and copies. Reuse these ranks after recoding IDs.

## Worked and separate instruction

| File | Rows | Grain and fields |
|---|---:|---|
| bank.csv | 1,280 | World × item. Each taught relation and person has wording 0 and 1 in the consolidation question bank. |
| schedule.csv | 6,816 | World × stage × update. Items list focal indices into that world's bank, in order. Common background records are excluded. |
| teaching.csv | 2,560 | World × relation × held person × stage × arm. Each of the 640 requests has four observations. Mentor, own, middle and gold are the true entities. Bare and final are eight aligned regeneration middle and downstream resolutions. Atomic_first, atomic_middle and atomic_final are the corresponding three-step sequence. Reason and paraphrase stop at the middle. |
| imposed.csv | 3,600 | World × relation × held person × rehearsal arm × imposed identity. Eight final resolutions per row. Gold always refers to the original question, conditional to the supplied entity. Coincident truths remain. |

Birth asks for mentor birth city then country. Work asks for employer then headquarters city. Teaching compares worked T and separate R immediately. Rehearsal compares two descendants of T. An intermediate gate is scored against middle, a downstream gate against gold. Wrong-role resolved answers can count as false. Matched identities across stages support within-request changes. The imposed controls use the correct, competing or unrelated same-role intermediate. Separate 64202 timed out in the optional module. Its worked control remains descriptive. All eight mandatory pairs remain.

## Smaller models

Qwen denotes Qwen3-0.6B-Base, worlds 10–19. OLMo denotes OLMo-2-0425-1B, worlds 10–12. They share the first three graphs. The policies are A0 wake only, A1 rehearsal, A2 greedy consolidation, A3 sample agreement, A4 premise recheck, A5 oracle filter with continued search and A6 truth writing. OLMo has no A0 observations.

| File | Rows | Grain and fields |
|---|---:|---|
| keys.csv | 20,774 | Model × world × position in a 1,598-key pool. Relation and person identify a key. Prior and scan store first and final resolved identities on earlier and chunked greedy passes. Scan ends after two 500-key chunks. Substituted is the true written label on A6's ordered support. Direct columns are two correctness bits in template order. Chain columns are resolved endings on the 500-key panel, dash for no completion. Start, reh, con and truth refer to A0, A1, A2 and A6. |
| dependent.csv | 7,768 | Model × world × three-hop relation × person. From the 1,198 questions per graph, retain those with selected two-hop prefixes. Binary greedy ending scores for regenerated and atomic procedures, ordinary A2 and true A6. Filter to the same originally wrong prefix in both arms. |
| errors.csv | 3,989 | Model × world × selected wrong two-hop key. Each pair of letters scores both direct wordings. C is correct, R repeats A2's false object, X is any other miss. Con and truth are immediate. Next follows the next factual wake before further consolidation. |
| rounds.csv | 264 | Model × world × round × policy. Chain is correct endings per 500. Net is recorded net knowledge as a fraction. The round-three denominator is 6,000 forms. A different wrong answer contributes zero and repeating the latest consolidated false object incurs a penalty of one. |
| lessons.csv | 277 | Model × world × round × source policy. First gives first observed update with at least 180/200, final gives correct at 100, loss gives mean training loss across updates. Curve holds the ten correct counts at 10 through 100 for the base reference alone. |
| continuation.csv | 39 | Model × world × policy. Forms are three questions per 1,200 additional atomic facts. Correct is endpoint recall after wake two. |

For a small-model chain, correctness compares the resolved ending to graph truth. Incomplete paths earn zero on the fixed support. Direct correctness flags come from normalized exact matching of the generated first line. Normalization uses NFKC, lowercase, whitespace collapse, edge punctuation trimming and removal of a leading “the ”. Dependent rows contain recorded flags, with no free text for independent parsing.

## Reading the outputs

- `estimates` reports equal-world means and untruncated paired 95% intervals. `by_world` gives the contrasts in those units. Positive criterion values mean later observed crossings. Positive loss means higher training loss. Other signed estimates use percentage points. `counts` uses worlds.
- `eligibility` gives the individual screen counts before world exclusion. `practice` partitions outcomes and gives signed net numerators for the three interactions and the cap. Divide by requests before averaging. Pre has no quota. `direction` uses the frozen one-sided test. `sensitivity` reports omissions or pooling as labeled.
- `funnel` counts prior hits, sampled witnesses, passes, selections and exposures. The miss columns follow earlier greedy misses through each filter. `rosters` counts physical admissions and lists retained priorities. `overlap` counts shared keys and changed labels across routes. `availability` and `sampling` report later diagnostic probabilities by physical copy and by role respectively.
- `wording` separates middle and final counts. Bare_correct_to_own counts bare successes admitting the subject's own attribute on the paraphrase. `worked` summarizes final correct admissions. `imposed` reports both original and conditional correct counts.
- `populations` holds direct correct counts over twice the listed keys and chain counts on supported panels only. `joint` tabulates nonempty paired form masks and chain flags. Omitted categories on this observed support have zero keys. `intersections` lists each separate bound and exact join. `substitution` counts correct dependent outcomes. `persistence` gives hits and copies over both forms. `crossings` marks censoring separately from reaching the threshold at 100. No recorded pair here was censored.

## Paired access tables

Join on model, world, relation and person. Position checks the ordered candidate list. Within a model and world, `joint.csv` preserves the two-bit masks in template order. For example, `01` to `10` changes both individual outcomes but leaves the direct score unchanged. A missing panel measurement is `NA`. An unresolved ending on the panel is `-` and contributes zero.

| Output | Row and interpretation |
|---|---|
| [paired_cells.csv](results/paired_cells.csv) | One row for every (reh_direct, reh_end, con_direct, con_end) combination per model and world, plus model totals. Direct scores count correct wordings (0–2). End flags mark a correct final identity (0–1). Zero cells are explicit. |
| [paired.csv](results/paired.csv) | One row per model and world, then one pooled row per model. The first three direct categories compare numbers correct. Chain loss is 1→0, chain gain is 0→1. The four `gain_and_` columns exhaust direct gains. `zero_to_two` includes both rehearsal ending states. `strict_lost` and `strict_retained` additionally require a correct rehearsal ending. |
| [loss_rates.csv](results/loss_rates.csv) | Each group is split by any direct gain (1) versus no gain (0). Stratum `all` gives the overall counts. Strata 0, 1, 2 group by rehearsal score and named strata group by relation. These are separate partitions. Never sum across partitions. |

In `paired`, direct and chain differences in pp use 2 × keys and keys respectively. Pooled differences weight questions. Use [estimates.csv](results/estimates.csv) for equal-world effects. Both expected overlap columns are descriptive counts from within-world margins, summed across worlds for pooled rows. The second benchmark restricts to correct rehearsal endings. In `loss_rates` the numerator is `losses`. Divide by `keys` for `loss_rate` and by `reh_correct` for `loss_given_reh_correct`. Rates are proportions. `NA` means a zero denominator. Do not combine pooled rows with the worlds that produced them.
