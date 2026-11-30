from src.moot import columns, heaven, load


def blame(train_csv):
    names, rows = load(train_csv)
    inputs, goals = columns(names)
    far = heaven(names, rows)
    scores = [far(r) for r in rows]
    effects = []
    for c in inputs:
        groups = {}
        for i in range(len(rows)):
            groups.setdefault(rows[i][c], []).append(scores[i])
        if len(groups) > 6:
            ordered = sorted(range(len(rows)), key=lambda i: rows[i][c])
            groups = {}
            for rank in range(len(ordered)):
                groups.setdefault(rank * 4 // len(ordered), []).append(scores[ordered[rank]])
        means = [sum(v) / len(v) for v in groups.values() if len(v) >= 5]
        if len(means) > 1:
            effects.append((max(means) - min(means), names[c]))
        else:
            effects.append((0, names[c]))
    effects.sort(reverse=True)
    return [name for gap, name in effects]