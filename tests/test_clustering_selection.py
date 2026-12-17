import numpy as np

from cse480.clustering import kmeans
from cse480.data import stratified_split
from cse480.selection import f_statistic, mrmr_fcq


def test_kmeans_recovers_well_separated_clusters():
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0], [10, 10], [-10, 10]], dtype=np.float32)
    X = np.concatenate([c + rng.normal(scale=0.5, size=(200, 2)) for c in centres]).astype(np.float32)
    C, inertia = kmeans(X, 3, n_init=2, seed=1)
    C = C[np.argsort(C[:, 0])]
    assert np.allclose(C, centres[np.argsort(centres[:, 0])], atol=0.3)
    assert inertia < 600 * 0.6


def test_stratified_split_keeps_class_proportions():
    y = np.repeat(np.arange(5), [100, 100, 101, 99, 100])
    tr, va = stratified_split(y, 0.2, 42)
    assert len(set(tr) & set(va)) == 0 and len(tr) + len(va) == len(y)
    counts = np.bincount(y[va], minlength=5)
    assert counts.tolist() == [20, 20, 20, 20, 20]
    tr2, va2 = stratified_split(y, 0.2, 42)
    assert np.array_equal(va, va2)  # deterministic


def test_f_statistic_matches_definition():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 30)
    X = np.stack([rng.normal(size=90), y + rng.normal(scale=0.1, size=90), np.ones(90)], axis=1)
    F = f_statistic(X, y)
    assert F[1] > 100 * max(F[0], 1e-9)  # informative column
    assert F[2] == 0.0  # constant column
    # against the textbook one-way ANOVA for column 1
    groups = [X[y == c, 1] for c in range(3)]
    grand = X[:, 1].mean()
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / 2
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups) / 87
    assert np.isclose(F[1], ssb / ssw)


def test_mrmr_fcq_penalises_redundant_copies():
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1, 2, 3], 50)
    a = (y == 0) + rng.normal(scale=0.2, size=200)  # informative about class 0
    b = (y == 1) + rng.normal(scale=0.2, size=200)  # informative about class 1, nearly uncorrelated with a
    X = np.stack([a, a + rng.normal(scale=0.02, size=200), rng.normal(size=200), b], axis=1)
    sel, rel = mrmr_fcq(X, y, 3)
    assert rel[2] < rel[0] and rel[2] < rel[3]
    assert sel[0] == int(np.argmax(rel))  # most relevant first (b)
    # then a (relevance / |corr(a, b)| ~ 0.31) beats its near-copy only marginally, and the noise column
    # (tiny relevance) never beats the near-copy even though the copy is ~0.999-correlated: ratio criterion
    assert sel == [3, 0, 1]
    # a K larger than the number of informative columns is capped by the library rule (relevance > 0)
    assert len(mrmr_fcq(np.stack([a, np.ones(200)], axis=1), y, 5)[0]) == 1
