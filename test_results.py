import csv
import hashlib
import re
import shutil
import tempfile
import unittest
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as ET

from analysis import GRAPHS, ROOT, Results, graph, groups, summarize, vote
from access import access, paired, substitution
from experiment.oracle import premises
from experiment.pool import fixed_panel
from lessons import lessons
from practice import practice, sub8
from reproduce import build, calculate
from teaching import teaching


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = calculate()

    def test_paper(self):
        for name, value in {
            'access.Qwen.direct': 88.52, 'access.Qwen.chain': -14.94,
            'access.OLMo.direct': 79.47, 'access.OLMo.chain': -8.60,
            'access.Qwen.outside': 3.57, 'access.OLMo.outside': 3.44,
            'access.Qwen.vs_start': 12.66, 'worked.interaction': 42.03,
            'practice.primary.regen': 18.86, 'practice.primary.atomic': 1.22,
            'practice.repeat.interaction': 15.99, 'substitution.Qwen.regen': 72.77,
            'substitution.OLMo.regen': 53.55, 'substitution.Qwen.atomic': -.36,
            'substitution.OLMo.atomic': -4.08, 'criterion.Qwen.round2': 4,
            'criterion.Qwen.round3': 1, 'continuation.Qwen.fresh': -.14,
            'continuation.OLMo.fresh': -.14, 'imposed.free_minus_imposed': 38.39
        }.items():
            self.assertAlmostEqual(summarize(self.results.series[name].values())[0], value, delta=.00501)
        self.assertEqual(self.results.counts['criterion.Qwen.round1.ties'], (10, 10))
        self.assertEqual(self.results.counts['criterion.OLMo.round1.ties'], (3, 3))
        self.assertEqual(self.results.counts['worked.atomic_ahead'], (8, 8))
        primary = self.results.series['practice.primary.interaction']
        self.assertGreater(min(primary.values()), 0)
        self.assertAlmostEqual(primary[64200], 100*((36-24)-(3-4))/61)
        for key, values in [('interaction', (17.64, 11.74, 23.55)), ('quarter', (6.79, -.72, 14.31))]:
            xs = self.results.series['practice.primary.'+key]
            self.assertEqual(tuple(round(x, 2) for x in summarize(xs.values())), values)

    def test_population(self):
        obs = self.results.tables['eligibility']
        self.assertEqual([x['world'] for x in obs if not x['observed']], [64202,64206,64207,64209,64211])
        self.assertEqual(sum(x['assigned'] for x in obs), 1708)
        self.assertEqual(sum(x['people'] for x in obs if x['observed']), 255)
        self.assertEqual(self.results.tables['direction'][0]['sign_p'], 1/128)
        a = self.results.tables['funnel']
        self.assertEqual([sum(x[k] for x in a) for k in ('queries','trajectories','passed','true_pass',
                          'selected','true_selected','prior_hit','witness','witnessed_miss','exposures')],
                         [10500,84000,8030,7369,5600,5152,5148,5148,4,56000])

    def test_recipient_crossings(self):
        self.assertEqual(self.results.series['criterion.Qwen.truth'],
                         {w: -10 if w in (10,12) else 10 if w == 15 else 0 for w in range(10,20)})
        self.assertEqual(self.results.series['criterion.OLMo.truth'], {10:0, 11:0, 12:0})

    def test_physical_quota(self):
        for route, expected in [('shortcut', [550,447,156,123]), ('atomic', [426,79,156,28])]:
            rows = [r for r in self.results.tables['rosters'] if r['panel']=='primary' and r['route']==route]
            self.assertEqual([sum(x[k] for x in rows) for k in ('slots','wrong','quarter','quarter_wrong')], expected)
        self.assertEqual(sum(x['changed'] for x in self.results.tables['overlap'] if x['panel']=='primary'), 85)

    def test_exact_intersections(self):
        for model, target in [('Qwen',(202,913,1115,891,1104)), ('OLMo',(49,306,355,289,342))]:
            rows = [r for r in self.results.tables['intersections'] if r['model']==model]
            def total(event, field):
                return sum(x[field] for x in rows if x['event']==event)
            self.assertEqual(tuple(total(e,'observed') for e in ('C','D','union')) +
                             (total('D','lower'), total('D','lower')+total('C','upper')), target)

    def test_paired_from_records(self):
        data = groups(ROOT/'data', 'keys', 'model world', GRAPHS)
        tables = self.results.tables
        for model, w in GRAPHS:
            def rows(name):
                return [x for x in tables[name] if (x['model'], x['world']) == (model, w)]
            g = graph(w)
            panel = set(fixed_panel(g, w, 500))
            chosen = [x for x in data[model, w][:1000] if x['scan_end'] != '-'][:800]
            masks = Counter()
            scores = Counter()
            for x in chosen:
                k = x['relation'], x['person']
                first, gold = [step[2] for step in premises(g, *k)]
                if k not in panel or (x['scan_first'], x['prior_first']) != (first, first):
                    continue
                if (x['scan_end'], x['prior_end']) != (gold, gold):
                    continue
                r, c = x['reh_direct'], x['con_direct']
                a, b = int(x['reh_chain'] == gold), int(x['con_chain'] == gold)
                masks[r, a, c, b] += 1
                scores[sum(map(int, r)), a, sum(map(int, c)), b] += 1
            self.assertEqual({(x['reh_forms'], x['reh_end'], x['con_forms'], x['con_end']): x['keys']
                              for x in rows('joint')}, masks)
            cells = rows('paired_cells')
            self.assertEqual(len(cells), 36)
            self.assertEqual({(x['reh_direct'], x['reh_end'], x['con_direct'], x['con_end']): x['keys']
                              for x in cells}, {k: scores[k] for k in product(range(3), range(2), range(3), range(2))})
            for arm in ('reh', 'con'):
                pop, = [x for x in rows('populations') if x['sample']=='main' and x['policy']==arm]
                self.assertEqual(scores.total(), pop['keys'])
                for field, column in [('direct', 'direct'), ('chain', 'end')]:
                    self.assertEqual(sum(x['keys']*x[arm+'_'+column] for x in cells), pop[field])
            summary, = rows('paired')
            self.assertEqual(summary['keys'], scores.total())
            for field in ('direct', 'chain'):
                self.assertAlmostEqual(summary[field+'_delta_pp'], self.results.series[f'access.{model}.{field}'][w])
            strict = {x['event']: x['observed'] for x in rows('intersections')}
            self.assertEqual((summary['strict_lost'], summary['strict_retained']), (strict['C'], strict['D']))
            self.assertLessEqual(strict['union'], summary['zero_to_two'])
            self.assertLessEqual(summary['zero_to_two'], summary['direct_gain'])

    def test_paired_totals_and_weighting(self):
        for model, expected in [('Qwen', (1416,1348,0,68,246,34,230,1073,32,13,1152,202,913)),
                                ('OLMo', (601,585,0,16,71,19,68,489,19,9,370,49,306))]:
            series = [x for x in self.results.tables['paired'] if x['model']==model]
            total, = [x for x in series if x['world']=='pooled']
            worlds = [x for x in series if x['world']!='pooled']
            fields = ('keys direct_gain direct_loss direct_same chain_loss chain_gain gain_and_loss '
                      'gain_and_both_right gain_and_chain_gain gain_and_both_wrong zero_to_two strict_lost strict_retained')
            self.assertEqual(tuple(total[f] for f in fields.split()), expected)
            for f in fields.split():
                self.assertEqual(total[f], sum(x[f] for x in worlds))
            for x in series:
                self.assertEqual(x['direct_gain']+x['direct_loss']+x['direct_same'], x['keys'])
                self.assertEqual(sum(x[k] for k in x if k.startswith('gain_and_')), x['direct_gain'])
            for metric in ('direct','chain'):
                value = summarize(self.results.series[f'access.{model}.{metric}'].values())[0]
                self.assertAlmostEqual(value, mean(x[metric+'_delta_pp'] for x in worlds))
                self.assertNotAlmostEqual(value, total[metric+'_delta_pp'])
            self.assertAlmostEqual(total['expected_overlap'],
                                   sum(x['chain_loss']*x['direct_gain']/x['keys'] for x in worlds))

    def test_all_transitions(self):
        # Include deteriorations, wording swaps and incorrect endings absent in some worlds.
        masks = ('00', '01', '10', '11')
        data = [dict(world=10, relation='works_in_city', reh_direct=r, con_direct=c,
                     reh_chain_ok=a, con_chain_ok=b) for r, c, a, b in product(masks, masks, range(2), range(2))]
        out = Results()
        paired('Qwen', 10, data, out)
        row, = out.tables['paired']
        self.assertEqual([row[k] for k in ('keys','direct_gain','direct_loss','direct_same','chain_loss','chain_gain')],
                         [64,20,20,24,16,16])
        self.assertEqual([v for k,v in row.items() if k.startswith('gain_and_')], [5]*4)
        self.assertEqual((row['strict_retained'], row['strict_lost']), (1,1))
        for x in out.tables['loss_rates']:
            self.assertEqual(x['loss_rate'], .25 if x['keys'] else 'NA')
            self.assertEqual(x['loss_given_reh_correct'], .5 if x['reh_correct'] else 'NA')

    def test_conditionals(self):
        for x in self.results.tables['paired']:
            rates = [r for r in self.results.tables['loss_rates']
                     if (r['model'],r['world']) == (x['model'],x['world'])]
            self.assertEqual(len(rates), 16)
            for flag in (1,0):
                group = {r['stratum']:r for r in rates if r['direct_gain']==flag}
                all_keys = group.pop('all')
                self.assertEqual(all_keys['losses'], x['gain_and_loss'] if flag else x['chain_loss']-x['gain_and_loss'])
                for field in ('keys','reh_correct','losses'):
                    for kind in (int,str):
                        self.assertEqual(sum(v[field] for k,v in group.items() if isinstance(k,kind)), all_keys[field])
                for den, rate in [('keys','loss_rate'),('reh_correct','loss_given_reh_correct')]:
                    self.assertEqual(all_keys[rate], all_keys['losses']/all_keys[den])

    def test_controls(self):
        rows = self.results.tables['worked']
        self.assertEqual([sum(x[k] for x in rows) for k in ('regen_worked','atomic_worked')], [295,328])
        self.assertEqual(len(self.results.series['imposed.correct']), 7)
        self.assertNotIn(64202, self.results.series['imposed.correct'])
        self.assertIn(64202, self.results.series['worked.interaction'])
        rows = [x for x in self.results.tables['wording'] if x['stage']=='teaching' and x['arm']=='worked']
        self.assertEqual([sum(x[k] for x in rows) for k in ('bare_C','paraphrase_C','bare_correct_to_own')], [279,1,214])
        self.assertEqual(sum(r['dependent'] for r in self.results.tables['substitution']), 3306)

    def test_vote(self):
        for s, y in (("AAABBB--","-"), ("AAAAA---","-"), ("AAAAAA--","A"), ("--------","-")):
            self.assertEqual(vote(s), y)
        self.assertEqual(vote("a"*48+"-"*16), "a")
        self.assertEqual(sub8(64), 1)
        self.assertEqual(sub8(5), 0)
        with self.assertRaises(ValueError):
            vote("A"*7)

    def test_exports(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            before = {p: p.read_bytes() for p in (ROOT/"data").iterdir()}
            build(path, self.results)
            self.assertEqual({x.name for x in path.iterdir()}, {x.name for x in (ROOT/"results").iterdir()})
            for f in path.iterdir():
                self.assertEqual(f.read_bytes(), (ROOT/"results"/f.name).read_bytes(), f.name)
            with self.assertRaises(ValueError):
                build(ROOT/"data", self.results)
            self.assertTrue(all(f.read_bytes()==b for f,b in before.items()))

    def test_svg(self):
        for name in ('practice','access'):
            root = ET.parse(ROOT/'results'/(name+'.svg')).getroot()
            self.assertEqual(root.attrib['role'], 'img')
            labels = [x.text for x in root.findall('{*}text')]
            if name == 'practice':
                series = self.results.series["practice.primary.interaction"]
                m, lo, hi = summarize(series.values())
                self.assertIn(f"{m:+.2f}", labels)
                self.assertIn(f"[{lo:.2f}, {hi:.2f}]", " ".join(labels))
                self.assertEqual([float(c.attrib['cx']) for c in root.findall('{*}circle')],
                                 [175+18*v for w,v in sorted(series.items())])
            else:
                bars = iter(root.findall('{*}rect')[1:])
                for m in ('Qwen','OLMo'):
                    for w in sorted(self.results.series[f'access.{m}.direct']):
                        for k in ('chain','direct'):
                            value = self.results.series[f'access.{m}.{k}'][w]
                            self.assertIn(f"{value:+.2f}", labels)
                            bar = next(bars)
                            self.assertAlmostEqual(float(bar.get('width')), abs(value)*3.65)
                            self.assertAlmostEqual(float(bar.get('x')), 277 + min(0, value)*3.65)
                self.assertIsNone(next(bars, None))

    def test_links_and_index(self):
        readme = (ROOT/'README.md').read_text(encoding="utf-8")
        links = set(re.findall(r'\]\(([^)]+)\)', readme))
        for name in links:
            self.assertTrue((ROOT/name).is_file(), name)
        for folder in ('data','results'):
            for f in (ROOT/folder).iterdir():
                self.assertIn(f.relative_to(ROOT).as_posix(), links)
        with (ROOT/'RESULTS.csv').open(encoding="utf8",newline="") as src:
            index = list(csv.DictReader(src))
        self.assertEqual(len({x["result_id"] for x in index}),len(index))
        self.assertTrue(set(self.results.series) <= {x["result_id"] for x in index})
        for model in ('Qwen','OLMo'):
            for name in ('joint','paired','strict','loss'):
                self.assertIn(name+'.'+model, {x['result_id'] for x in index})
        for row in index:
            for path in (row['inputs']+" "+row['outputs']).split():
                self.assertIn(path,links)

    def test_hashes(self):
        for line in (ROOT/'SHA256SUMS.txt').read_text().splitlines():
            h, name = line.split('  ',1)
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(), h, name)


class Rejections(unittest.TestCase):
    def damage(self, run, name, mutate):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)/"data"
            shutil.copytree(ROOT/"data", folder)
            file = folder/(name+".csv")
            with file.open(newline="") as f:
                rows = list(csv.DictReader(f))
            mutate(rows)
            with file.open("w",newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaises(ValueError):
                run(folder, Results())

    def test_missing_world(self):
        self.damage(access, "keys", lambda a: a.__delitem__(slice(-1598,None)))

    def test_damaged_pool(self):
        for mutate in [lambda a: a.pop(0), lambda a: a.append(a[0]),
                       lambda a: a[0].update(position="1"), lambda a: a[0].update(scan_first="-"),
                       lambda a: a[0].update(substituted="NA"), lambda a: a[1000].update(scan_first="P0"),
                       lambda a: a[0].update(con_direct="2"),
                       lambda a: next(x for x in a if x['reh_chain']!='NA').update(con_chain="NA"),
                       lambda a: next(x for x in a if x['reh_chain']!='NA').update(con_chain="C900")]:
            self.damage(access, "keys", mutate)

    def test_support_before_scoring(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'keys.csv'
            with (ROOT/'data/keys.csv').open(newline='') as f:
                data = list(csv.DictReader(f))
            g = graph(10)
            valid = []
            for x in data[:1000]:
                first, gold = [step[2] for step in premises(g, x['relation'], x['person'])]
                if (x['substituted']==x['prior_end']==x['scan_end']==gold
                        and x['scan_first']==x['prior_first']==first and x['reh_chain']==x['con_chain']==gold):
                    valid.append(x)
            for x, field in zip(valid, ('prior_first','scan_first','prior_end','scan_end')):
                current = x[field]
                x[field] = current[0]+('1' if current.endswith('0') else '0')
            valid[4]['con_chain'] = '-'
            with path.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=data[0].keys())
                writer.writeheader()
                writer.writerows(data)
            results = Results()
            access(path.parent, results)
            x = results.tables['paired'][0]
            self.assertEqual((x['keys'], x['chain_loss']), (144-4, 32+1))

    def test_exchanged_policy_columns(self):
        def swap(rows):
            for x in rows:
                x['con_direct'], x['reh_direct'] = x['reh_direct'], x['con_direct']
        self.damage(lambda folder, result: calculate(folder, 'access'), 'keys', swap)

    def test_duplicate_world(self):
        self.damage(lessons, "lessons", lambda a: a.append(a[0]))

    def test_invalid_vote_count(self):
        self.damage(practice, "votes", lambda a: a[0].update(draws=" ".join(a[0]["draws"].split()[1:])))

    def test_swapped_arms(self):
        self.damage(practice, "votes", lambda a: a[0].update(role="competing"))

    def test_inconsistent_repeat(self):
        self.damage(practice, "votes", lambda a: a.remove(next(x for x in a if x["panel"]=="repeat")))

    def test_exclusion(self):
        self.damage(practice, "screen", lambda a: a[0].update(reason="qualified"))

    def test_impossible_threshold(self):
        self.damage(lessons, "lessons", lambda a: a[1].update(first="41"))

    def test_impossible_denominator(self):
        self.damage(teaching, "teaching", lambda a: a.pop())

    def test_dependency(self):
        self.damage(substitution, "dependent", lambda a: a[0].update(person="P999"))

    def test_status(self):
        self.damage(practice, "votes", lambda a: a[0].update(status="C"))
