import csv
import math


def load(path):
    f = open(path, newline="")
    table = list(csv.reader(f))
    f.close()
    names = [h.strip() for h in table[0]]
    rows = []
    for line in table[1:]:
        rows.append([float(c) for c in line])
    return names, rows


def columns(names):
    inputs = []
    goals = []
    for i in range(len(names)):
        last = names[i][-1]
        if last == "+" or last == "-":
            goals.append(i)
        elif last != "X":
            inputs.append(i)
    return inputs, goals


def heaven(names, rows):
    inputs, goals = columns(names)
    lo = {}
    hi = {}
    for g in goals:
        col = [r[g] for r in rows]
        lo[g] = min(col)
        hi[g] = max(col)

    def far(row):
        total = 0
        for g in goals:
            x = (row[g] - lo[g]) / (hi[g] - lo[g] + 1e-32)
            target = 1 if names[g][-1] == "+" else 0
            total += (x - target) ** 2
        return math.sqrt(total / len(goals))
    return far


def distance(names, rows):
    inputs, goals = columns(names)
    lo = {}
    span = {}
    for c in inputs:
        col = [r[c] for r in rows]
        lo[c] = min(col)
        span[c] = max(col) - min(col) + 1e-32

    def dist(a, b):
        total = 0
        for c in inputs:
            total += ((a[c] - b[c]) / span[c]) ** 2
        return math.sqrt(total)
    return dist


def tree(rows, dist, rng, leaf):
    def cut(ids):
        if len(ids) <= leaf:
            return [ids]
        start = rng.choice(ids)
        a = max(ids, key=lambda i: dist(rows[start], rows[i]))
        b = max(ids, key=lambda i: dist(rows[a], rows[i]))
        left = []
        right = []
        for i in ids:
            if dist(rows[i], rows[a]) <= dist(rows[i], rows[b]):
                left.append(i)
            else:
                right.append(i)
        if len(left) == 0 or len(right) == 0:
            return [ids]
        return cut(left) + cut(right)
    return cut(list(range(len(rows))))