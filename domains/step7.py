import csv
import math
import random

from src.moot import columns, distance, tree


def read_blind(path):
    f = open(path, newline="")
    table = list(csv.reader(f))
    f.close()
    names = [h.strip() for h in table[0]]
    rows = []
    for line in table[1:]:
        row = []
        for c in line:
            try:
                row.append(float(c))
            except ValueError:
                row.append(None)
        rows.append(row)
    return names, rows


def score(seen, i, names, goals, use):
    total = 0
    for g in use:
        values = [seen[j][names[g]] for j in seen]
        lo = min(values)
        hi = max(values)
        x = (seen[i][names[g]] - lo) / (hi - lo + 1e-32)
        target = 1 if names[g][-1] == "+" else 0
        total += (x - target) ** 2
    return math.sqrt(total / len(use))


def choose(blind_csv, label, budget=30, goal=None):
    names, rows = read_blind(blind_csv)
    inputs, goals = columns(names)
    use = goals
    if goal is not None:
        use = [g for g in goals if names[g] == goal]
    rng = random.Random(1)
    dist = distance(names, rows)
    groups = tree(rows, dist, rng, max(2, len(rows) // (budget // 2)))
    seen = {}
    for ids in groups:
        if len(seen) >= budget // 2:
            break
        i = rng.choice(ids)
        seen[i] = label(i)
    while len(seen) < budget:
        best = min(seen, key=lambda i: score(seen, i, names, goals, use))
        near = [j for j in range(len(rows)) if j not in seen]
        j = min(near, key=lambda j: dist(rows[best], rows[j]))
        seen[j] = label(j)
    return min(seen, key=lambda i: score(seen, i, names, goals, use))