from src.moot import columns, heaven, load


def fix(train_csv, row, frozen=()):
    names, rows = load(train_csv)
    inputs, goals = columns(names)
    far = heaven(names, rows)
    order = sorted(range(len(rows)), key=lambda i: far(rows[i]))
    good = order[:len(rows) // 10]
    best = None
    best_gap = None
    for i in good:
        gap = 0
        ok = True
        for c in inputs:
            same = rows[i][c] == row[names[c]]
            if not same:
                if names[c] in frozen:
                    ok = False
                    break
                gap += 1
        if ok and (best_gap is None or gap < best_gap):
            best_gap = gap
            best = i
    if best is None:
        return dict(row)
    out = {}
    for c in inputs:
        out[names[c]] = rows[best][c]
    return out