"""Templates for the synthetic world.

Slots: {s} is the subject, {o} the object.

- Training (wake): 8 statements and 4 question-answer pairs per atomic relation.
- Evaluation only: 3 held-out questions per atomic relation and 2 per derived relation.
  They never appear in training data.
- Consolidation: 4 statements and 2 question-answer pairs per derived relation.

Evaluation questions end with "\\nA:" and the model generates the answer.
The first training statement of each atomic relation, and the first consolidation statement of
each derived relation, is the canonical step used in step-by-step chains.
"""

from __future__ import annotations

import re

from .relations import ATOMIC, DERIVED

TRAIN_STATEMENTS = {
    "works_at": [
        "{s} works at {o}.",
        "{s} is employed by {o}.",
        "{o} employs {s}.",
        "{s} has a job at {o}.",
        "{s} is on the staff of {o}.",
        "{s} holds a position at {o}.",
        "Every weekday, {s} goes to work at {o}.",
        "{s} earns a living at {o}.",
    ],
    "born_in": [
        "{s} was born in {o}.",
        "{s} is a native of {o}.",
        "{o} is the birthplace of {s}.",
        "{s} came into the world in {o}.",
        "The city where {s} was born is {o}.",
        "{s}'s place of birth is {o}.",
        "{s} entered life in the city of {o}.",
        "Records list {o} as the birthplace of {s}.",
    ],
    "mentor": [
        "{s}'s mentor is {o}.",
        "{s} is mentored by {o}.",
        "{o} mentors {s}.",
        "{o} is the mentor of {s}.",
        "{s} learned the trade from {o}, a mentor.",
        "{s} was trained by {o}.",
        "{o} guides {s} as a mentor.",
        "{s} turns to {o} for mentoring.",
    ],
    "headquartered_in": [
        "{s} is headquartered in {o}.",
        "{s} has its headquarters in {o}.",
        "The headquarters of {s} are in {o}.",
        "{s} is based in {o}.",
        "{o} is home to the headquarters of {s}.",
        "{s} runs its operations from {o}.",
        "The main office of {s} is in {o}.",
        "{s} keeps its head office in {o}.",
    ],
    "located_in": [
        "{s} is located in {o}.",
        "{s} is a city in {o}.",
        "{o} contains the city of {s}.",
        "{s} lies within {o}.",
        "{s} belongs to {o}.",
        "The city of {s} is part of {o}.",
        "{s} can be found in {o}.",
        "{o} is the country where {s} lies.",
    ],
}

TRAIN_QA = {
    "works_at": [
        "Q: Where does {s} work?\nA: {o}",
        "Q: Which organisation employs {s}?\nA: {o}",
        "Q: Who is {s}'s employer?\nA: {o}",
        "Q: For which organisation does {s} work?\nA: {o}",
    ],
    "born_in": [
        "Q: Where was {s} born?\nA: {o}",
        "Q: What is {s}'s birthplace?\nA: {o}",
        "Q: In which city was {s} born?\nA: {o}",
        "Q: Which city is {s} a native of?\nA: {o}",
    ],
    "mentor": [
        "Q: Who is {s}'s mentor?\nA: {o}",
        "Q: Who mentors {s}?\nA: {o}",
        "Q: By whom is {s} mentored?\nA: {o}",
        "Q: Who is the mentor of {s}?\nA: {o}",
    ],
    "headquartered_in": [
        "Q: Where is {s} headquartered?\nA: {o}",
        "Q: In which city is {s} based?\nA: {o}",
        "Q: Where are the headquarters of {s}?\nA: {o}",
        "Q: Which city hosts {s}'s head office?\nA: {o}",
    ],
    "located_in": [
        "Q: In which country is {s}?\nA: {o}",
        "Q: Where is {s} located?\nA: {o}",
        "Q: Which country contains {s}?\nA: {o}",
        "Q: What country is {s} part of?\nA: {o}",
    ],
}

EVAL_ATOMIC = {
    "works_at": [
        "Q: At which organisation is {s} employed?\nA:",
        "Q: Name the employer of {s}.\nA:",
        "Q: {s} draws a salary from which organisation?\nA:",
    ],
    "born_in": [
        "Q: What city does {s} come from originally?\nA:",
        "Q: Name the city of {s}'s birth.\nA:",
        "Q: {s} was born in which city?\nA:",
    ],
    "mentor": [
        "Q: Name the person who mentors {s}.\nA:",
        "Q: Which person serves as {s}'s mentor?\nA:",
        "Q: {s} is guided by which mentor?\nA:",
    ],
    "headquartered_in": [
        "Q: Which city is the headquarters of {s} in?\nA:",
        "Q: Name the city where {s} has its main office.\nA:",
        "Q: {s} is headquartered in which city?\nA:",
    ],
    "located_in": [
        "Q: {s} is located in which country?\nA:",
        "Q: Name the country that {s} belongs to.\nA:",
        "Q: Which country is the city of {s} in?\nA:",
    ],
}

EVAL_DERIVED = {
    "works_in_city": [
        "Q: In which city does {s} work?\nA:",
        "Q: Name the city where {s}'s workplace is.\nA:",
    ],
    "born_in_country": [
        "Q: In which country was {s} born?\nA:",
        "Q: Name the country of {s}'s birth.\nA:",
    ],
    "mentor_employer": [
        "Q: Where does {s}'s mentor work?\nA:",
        "Q: Name the organisation that employs the mentor of {s}.\nA:",
    ],
    "mentor_birth_city": [
        "Q: In which city was {s}'s mentor born?\nA:",
        "Q: Name the birthplace of the mentor of {s}.\nA:",
    ],
    "works_in_country": [
        "Q: In which country does {s} work?\nA:",
        "Q: Name the country where {s}'s employer is headquartered.\nA:",
    ],
    "mentor_work_city": [
        "Q: In which city does {s}'s mentor work?\nA:",
        "Q: Name the city where the mentor of {s} works.\nA:",
    ],
    "mentor_birth_country": [
        "Q: In which country was {s}'s mentor born?\nA:",
        "Q: Name the country where the mentor of {s} was born.\nA:",
    ],
}

CONSOLIDATION_STATEMENTS = {
    "works_in_city": [
        "{s} works in {o}.",
        "{s}'s workplace is in {o}.",
        "{s} works in the city of {o}.",
        "The city where {s} works is {o}.",
    ],
    "born_in_country": [
        "{s} was born in the country of {o}.",
        "{s}'s country of birth is {o}.",
        "{s} is a native of the country {o}.",
        "The country where {s} was born is {o}.",
    ],
    "mentor_employer": [
        "{s}'s mentor works at {o}.",
        "The mentor of {s} is employed by {o}.",
        "{o} employs the mentor of {s}.",
        "{s}'s mentor has a job at {o}.",
    ],
    "mentor_birth_city": [
        "{s}'s mentor was born in {o}.",
        "The mentor of {s} is a native of {o}.",
        "{o} is the birthplace of {s}'s mentor.",
        "{s}'s mentor comes from the city of {o}.",
    ],
    "works_in_country": [
        "{s} works in the country of {o}.",
        "{s}'s job is in the country {o}.",
        "The country where {s} works is {o}.",
        "{s} is employed in the country of {o}.",
    ],
    "mentor_work_city": [
        "{s}'s mentor works in {o}.",
        "The mentor of {s} works in the city of {o}.",
        "{s}'s mentor has a workplace in {o}.",
        "The city where {s}'s mentor works is {o}.",
    ],
    "mentor_birth_country": [
        "{s}'s mentor was born in the country of {o}.",
        "The mentor of {s} is a native of the country {o}.",
        "{s}'s mentor's country of birth is {o}.",
        "The country where {s}'s mentor was born is {o}.",
    ],
}

CONSOLIDATION_QA = {
    "works_in_city": [
        "Q: Which city does {s} work in?\nA: {o}",
        "Q: Where is {s}'s workplace?\nA: {o}",
    ],
    "born_in_country": [
        "Q: Which country was {s} born in?\nA: {o}",
        "Q: What is {s}'s country of birth?\nA: {o}",
    ],
    "mentor_employer": [
        "Q: Where is {s}'s mentor employed?\nA: {o}",
        "Q: Which organisation employs {s}'s mentor?\nA: {o}",
    ],
    "mentor_birth_city": [
        "Q: Where was {s}'s mentor born?\nA: {o}",
        "Q: What is the birthplace of {s}'s mentor?\nA: {o}",
    ],
    "works_in_country": [
        "Q: Which country does {s} work in?\nA: {o}",
        "Q: In what country is {s}'s job?\nA: {o}",
    ],
    "mentor_work_city": [
        "Q: Which city does {s}'s mentor work in?\nA: {o}",
        "Q: Where is the workplace of {s}'s mentor?\nA: {o}",
    ],
    "mentor_birth_country": [
        "Q: Which country was {s}'s mentor born in?\nA: {o}",
        "Q: What is the country of birth of {s}'s mentor?\nA: {o}",
    ],
}


# Chained recall: one fixed zero-shot single-hop
# question per atomic relation, used for each hop of a depth-2 chain. Distinct from the training,
# consolidation, held-out evaluation and few-shot prompt phrasings.
COMPOSITION_HOP = {
    "works_at": "Q: What organisation does {s} work for?\nA:",
    "born_in": "Q: What is the city of birth of {s}?\nA:",
    "mentor": "Q: Who acts as a mentor to {s}?\nA:",
    "headquartered_in": "Q: In what city does {s} have its headquarters?\nA:",
    "located_in": "Q: In what country is the city of {s} situated?\nA:",
}


# The shortcut's derived hop at depth 3:
# one fixed zero-shot question per derived relation that is the prefix of a depth-3 relation
# (relations.SHORTCUT_PREFIX). Disjoint from every other phrasing, and not an atomic composition template
# with "the mentor of {s}" put in the subject slot.
COMPOSITION_DERIVED_HOP = {
    "works_in_city": "Q: What city does {s} go to work in?\nA:",
    "mentor_employer": "Q: Which organisation is the mentor of {s} employed at?\nA:",
    "mentor_birth_city": "Q: Which city was the mentor of {s} born in?\nA:",
}




def train_templates(relation: str) -> list[tuple[str, str]]:
    """The 12 wake templates of an atomic relation as (template_id, template)."""
    stmts = [(f"{relation}/train_stmt/{i}", t) for i, t in enumerate(TRAIN_STATEMENTS[relation])]
    qas = [(f"{relation}/train_qa/{i}", t) for i, t in enumerate(TRAIN_QA[relation])]
    return stmts + qas
