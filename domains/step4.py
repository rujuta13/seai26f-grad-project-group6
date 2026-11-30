import math

from src.moot import heaven, load


def setup(train_csv):
    names, rows = load(train_csv)
    far = heaven(names, rows)
    scores = sorted(far(r) for r in rows)
    mean = sum(scores) / len(scores)
    var = sum((s - mean) ** 2 for s in scores) / len(scores)
    return names, far, scores, mean, math.sqrt(var)


def dist_of(names, far, row):
    return far([row[n] for n in names])


def stream(train_csv, rows):
    names, far, scores, mean, sd = setup(train_csv)
    cutoff = scores[len(scores) // 4]
    keep = []
    for row in rows:
        keep.append(dist_of(names, far, row) <= cutoff)
    return keep


def drift(train_csv, rows):
    names, far, scores, mean, sd = setup(train_csv)
    size = 20
    recent = []
    for i in range(len(rows)):
        recent.append(dist_of(names, far, rows[i]))
        if len(recent) > size:
            recent.pop(0)
        if len(recent) == size:
            now = sum(recent) / size
            if now > mean + 3 * sd / math.sqrt(size):
                return i
    return None