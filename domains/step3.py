import math


def cliffs(xs, ys):
    more = 0
    less = 0
    for x in xs:
        for y in ys:
            if x > y:
                more += 1
            elif x < y:
                less += 1
    return abs(more - less) / (len(xs) * len(ys))


def ks(xs, ys):
    xs = sorted(xs)
    ys = sorted(ys)
    worst = 0
    for v in xs + ys:
        a = sum(1 for x in xs if x <= v) / len(xs)
        b = sum(1 for y in ys if y <= v) / len(ys)
        worst = max(worst, abs(a - b))
    return worst


def same(xs, ys):
    n = len(xs)
    m = len(ys)
    limit = 1.36 * math.sqrt((n + m) / (n * m))
    return cliffs(xs, ys) <= 0.197 and ks(xs, ys) <= limit