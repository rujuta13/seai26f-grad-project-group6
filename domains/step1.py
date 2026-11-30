import random

from src.moot import distance, heaven, load, tree


def families(train_csv):
    names, rows = load(train_csv)
    dist = distance(names, rows)
    groups = tree(rows, dist, random.Random(1), int(len(rows) ** 0.5))
    label = {}
    for k in range(len(groups)):
        for i in groups[k]:
            label[i] = k
    return [label[i] for i in range(len(rows))]


def best(train_csv):
    names, rows = load(train_csv)
    far = heaven(names, rows)
    order = sorted(range(len(rows)), key=lambda i: far(rows[i]))
    return order[:len(rows) // 20]