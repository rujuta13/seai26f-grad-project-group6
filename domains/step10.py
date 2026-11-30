from domains.step2 import guess
from src.moot import columns, load


def race(train_csv, test_csv):
    names, train = load(train_csv)
    names2, test = load(test_csv)
    inputs, goals = columns(names)
    lo = {}
    hi = {}
    for g in goals:
        col = [r[g] for r in train]
        lo[g] = min(col)
        hi[g] = max(col)
    ours = 0
    mean_err = 0
    count = 0
    for r in test:
        row = {}
        for k in range(len(names)):
            row[names[k]] = r[k]
        said = guess(train_csv, row)
        for g in goals:
            span = hi[g] - lo[g] + 1e-32
            avg = sum(t[g] for t in train) / len(train)
            ours += abs(said[names[g]][0] - r[g]) / span
            mean_err += abs(avg - r[g]) / span
            count += 1
    out = {"ours": ours / count, "mean": mean_err / count}
    try:
        from sklearn.ensemble import RandomForestRegressor
        x = [[t[c] for c in inputs] for t in train]
        forest = 0
        for g in goals:
            model = RandomForestRegressor(n_estimators=100, random_state=1)
            model.fit(x, [t[g] for t in train])
            guesses = model.predict([[t[c] for c in inputs] for t in test])
            for k in range(len(test)):
                forest += abs(guesses[k] - test[k][g]) / (hi[g] - lo[g] + 1e-32)
        out["forest"] = forest / count
    except ImportError:
        pass
    return out