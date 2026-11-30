from domains.step5 import blame
from src.moot import columns, heaven, load


def pct(values, x):
    below = sum(1 for v in values if v <= x)
    return 100 * below / len(values)


def explain(train_csv):
    names, rows = load(train_csv)
    inputs, goals = columns(names)
    far = heaven(names, rows)
    order = sorted(range(len(rows)), key=lambda i: far(rows[i]))
    top = order[:len(rows) // 20]
    text = "The best 5% of rows are the ones closest to the ideal on all goals ("
    text += ", ".join(names[g] for g in goals) + "). "
    for name in blame(train_csv)[:3]:
        c = names.index(name)
        best_avg = sum(rows[i][c] for i in top) / len(top)
        all_avg = sum(r[c] for r in rows) / len(rows)
        text += name + " averages " + str(round(best_avg, 2)) + " in the best rows versus "
        text += str(round(all_avg, 2)) + " overall, so it separates good rows from bad ones. "
    return text


def why(train_csv, row):
    names, rows = load(train_csv)
    inputs, goals = columns(names)
    far = heaven(names, rows)
    scores = [far(r) for r in rows]
    mine = far([row[n] for n in names])
    place = pct(scores, mine)
    if place <= 25:
        verdict = "good"
    elif place >= 75:
        verdict = "bad"
    else:
        verdict = "middling"
    text = "This row is " + verdict + ": its distance to heaven is " + str(round(mine, 3))
    text += ", better than " + str(round(100 - place)) + "% of the training rows. "
    for g in goals:
        text += names[g] + " is " + str(round(row[names[g]], 2)) + ". "
    return text