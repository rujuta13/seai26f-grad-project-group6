import random

from src.moot import columns, distance, load, tree

cache = {}


def build(train_csv):
    if train_csv in cache:
        return cache[train_csv]
    names, rows = load(train_csv)
    inputs, goals = columns(names)
    dist = distance(names, rows)
    groups = tree(rows, dist, random.Random(1), int(len(rows) ** 0.5))
    leaves = []
    for ids in groups:
        center = {}
        for c in inputs:
            center[c] = sum(rows[i][c] for i in ids) / len(ids)
        leaves.append((center, [rows[i] for i in ids]))
    cache[train_csv] = (names, goals, dist, leaves)
    return cache[train_csv]


def guess(train_csv, row):
    names, goals, dist, leaves = build(train_csv)
    inputs, goals = columns(names)
    mine = {}
    for k in range(len(names)):
        mine[k] = row.get(names[k], 0)
    best_leaf = None
    best_d = None
    for center, members in leaves:
        total = 0
        for c in inputs:
            total += (mine[c] - center[c]) ** 2
        if best_d is None or total < best_d:
            best_d = total
            best_leaf = members
    out = {}
    for g in goals:
        vals = sorted(r[g] for r in best_leaf)
        mid = sum(vals) / len(vals)
        low = vals[int(len(vals) * 0.1)]
        high = vals[int(len(vals) * 0.9)]
        out[names[g]] = (mid, low, high)
    return out