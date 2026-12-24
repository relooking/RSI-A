"""Demonstration fixture only. No weights, optimizer or empirical outcomes."""
import unittest
from collections import Counter
from fractions import Fraction

from experiment import templates, worked
from experiment.documents import probe_facts, probe_records, wake_records
from experiment.hops import EntityIndex, greedy_chains, resolve_answer
from experiment.oracle import answer
from experiment.pool import candidate_pool, fixed_panel
from experiment.recipe import packet, select
from experiment.relations import ATOMIC, DERIVED
from experiment.world import build_world, shortcut_conflicts


class Scripted:
    def __init__(self, outputs):
        self.outputs = iter(outputs)

    def greedy(self, prompts, max_new_tokens, stop):
        return [next(self.outputs)]*len(prompts)


class Fixture(unittest.TestCase):
    def test_graph(self):
        world = build_world(10, 2)
        self.assertEqual(world.upto(1), build_world(10))
        self.assertFalse(shortcut_conflicts(world))
        self.assertEqual(len(world.atomic_facts(2)), 1200)
        self.assertEqual(len(wake_records(world, 2)), 4500)
        self.assertEqual(len(fixed_panel(world, 10, 500)), 500)
        facts = probe_facts(world, 10)
        self.assertEqual(len({s for r, s, o in facts}), 200)
        self.assertEqual(len(probe_records(facts, 100, 32, 10)), 3200)

    def test_templates(self):
        for r in ATOMIC:
            self.assertEqual(len(templates.train_templates(r)), 12)
            self.assertEqual(len(templates.EVAL_ATOMIC[r]), 3)
            self.assertFalse(set(templates.EVAL_ATOMIC[r]) & {x.split(" {o}")[0] for x in templates.TRAIN_QA[r]})
        for r in DERIVED:
            self.assertEqual(len(templates.CONSOLIDATION_STATEMENTS[r]), 4)
            self.assertEqual(len(templates.EVAL_DERIVED[r]), 2)
            self.assertFalse(set(templates.EVAL_DERIVED[r]) & {x.split(" {o}")[0] for x in templates.CONSOLIDATION_QA[r]})

    def test_packet(self):
        world = build_world(10)
        index = EntityIndex(world.names_by_type())
        self.assertIsNone(resolve_answer("P1", "works_at", index))
        self.assertEqual(resolve_answer("the o0.", "works_at", index), "O0")
        first = candidate_pool(world, 10, 1, 1)
        stopped = greedy_chains(Scripted(["unknown"]), index, "", first, 16)
        self.assertEqual(stopped[0]["stopped_at"], 1)
        selected = select(Scripted(["O0", "C0"]), world, budget=1)
        self.assertEqual(selected[0]["object"], "C0")
        for arm in ("A1","A2","A6"):
            stream, counts = packet(world, arm, selected, ["A neutral fixture."], 5)
            self.assertEqual(len(stream), 160)
            self.assertEqual(counts["items"]["conclusions"], 0 if arm=="A1" else 80)
            if arm == "A6":
                self.assertEqual(stream[0].object, answer(world, *first[0]))
        self.assertEqual(selected[0]["object"], "C0")

    def test_teaching(self):
        panel = worked.cases(build_world(64200), 64200)
        self.assertEqual(len(panel), 160)
        order = worked.teaching_order(panel, 64200)
        self.assertEqual(len(order), 500)
        self.assertEqual(set(Counter(i for b in order for i in b).values()), {50})
        row = dict(ids=[1, 2, 3], first_target=1)
        for parts in ([row], [row]*3):
            terms = worked.combine([row], [parts]*5)
            self.assertEqual(sum(a+b for x,a,b in terms), Fraction(1))
            self.assertEqual(sum(b for x,a,b in terms[1:]), Fraction(1,8*(len(parts)+1)))
