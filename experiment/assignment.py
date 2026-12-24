"""Complementary allocation before competence screening."""
import random
from collections import defaultdict, deque

FORMS = {"born_in": "The birthplace for {s} is {o}.", "works_at": "The employer for {s} is {o}."}


def assign(world, lengths, seed):
    rng = random.Random(seed)
    people = [s for s in world.people if s in world.mentor and world.person_round[s] == 1]
    rng.shuffle(people)
    forest = defaultdict(dict)
    slots = defaultdict(lambda: [[], []])
    cycles = {}
    number = 0

    def vertex(s, rel):
        return rel, world.relation_map(rel)[s], lengths[s, rel]

    for person in people:
        start, end = (vertex(person, rel) for rel in FORMS)
        via = {start: None}
        queue = deque([start])
        while queue and end not in via:
            node = queue.popleft()
            for other, subject in forest[node].items():
                if other not in via:
                    via[other] = node, subject
                    queue.append(other)
        if end not in via:
            forest[start][end] = forest[end][start] = person
            continue
        cycle = [person]
        node = end
        while node != start:
            prev, subject = via[node]
            cycle.append(subject)
            del forest[node][prev], forest[prev][node]
            node = prev
        number += 1
        first = rng.randrange(2)
        for i, subject in enumerate(cycle):
            cycles[subject] = number, i
            for j, rel in enumerate(FORMS):
                slots[vertex(subject, rel)][(first+i+j) % 2].append((subject, rel))
    pairs = []
    for left, right in slots.values():
        if len(left) != len(right):
            raise ValueError("Unbalanced cycle")
        pairs.extend(zip(left, right))
    rng.shuffle(pairs)
    return pairs, cycles
