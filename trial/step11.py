"""step11.py: family labels for the player pool, and the shortlist of players
who are both strong and good from the spot.

Goals in the player file are Strength+ and Penalties+, so "strong and good
from the spot" is the Pareto-style shortlist over those goals, which step1
already computes. `best` delegates to it unchanged.

`families` reuses step1's loading and flag matrix. It is the same k-means and
silhouette search as step1.families, except that the silhouette score is
estimated on a seeded sample. A full silhouette matrix on about 17,000 rows
would need roughly 2.3 GB, so the sample keeps the search tractable.
"""
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from step1 import _load, _input_matrix, best as _step1_best

_SILHOUETTE_SAMPLE = 2000  # rows used to estimate each silhouette score
_SEED = 0


def families(train_csv) -> list[int]:
    """One family label per data row of train_csv, in file order.

    Clusters the flag (input) columns with k-means. The number of clusters
    (3..8) is chosen by silhouette score, estimated on a seeded sample of rows.
    """
    rows, input_cols, _, _ = _load(train_csv)
    n = len(rows)
    if n == 0:
        return []
    if not input_cols:
        return [0] * n

    X = _input_matrix(rows, input_cols)

    best_labels, best_score = None, float("-inf")
    for k in range(3, min(8, n - 1) + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=_SEED)
        labels = km.fit_predict(X)
        if len(set(labels.tolist())) < 2:
            continue
        score = silhouette_score(
            X,
            labels,
            sample_size=min(n, _SILHOUETTE_SAMPLE),
            random_state=_SEED,
        )
        if score > best_score:
            best_labels, best_score = labels, score

    if best_labels is None:
        # Too few rows for a silhouette search: a single family.
        return [0] * n
    return [int(lab) for lab in best_labels]


def best(train_csv) -> list[int]:
    """Row indices of the players who are best on all goals together.

    These are the Pareto-front rows (no other row is at least as good on every
    goal and strictly better on one), ranked by mean min-max-normalised goal
    value and capped at 5% of rows. Indices are returned best first.
    """
    return _step1_best(train_csv)

