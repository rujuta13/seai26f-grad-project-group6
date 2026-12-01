import math

from domains.step2 import guess
from src.moot import columns, load


def odd(train_csv, rows):
    names, train = load(train_csv)
    inputs, goals = columns(names)
    spread = {}
    for g in goals:
        col = [r[g] for r in train]
        mean = sum(col) / len(col)
        spread[names[g]] = math.sqrt(sum((x - mean) ** 2 for x in col) / len(col)) + 1e-32
    out = []
    for row in rows:
        said = guess(train_csv, row)
        total = 0
        for name in spread:
            total += abs(row[name] - said[name][0]) / spread[name]
        out.append(total)
    return out