import numpy as np
import pytest

from cse480 import knn, metrics


def test_standardiser_uses_train_stats_only():
    rng = np.random.default_rng(0)
    X = rng.normal(3, 2, size=(100, 5)).astype(np.float32)
    X[:, 4] = 1.0  # constant column
    s = knn.Standardiser().fit(X)
    Z = s.transform(X)
    assert np.allclose(Z[:, :4].mean(axis=0), 0, atol=1e-5) and np.allclose(Z[:, :4].std(axis=0), 1, atol=1e-4)
    assert np.allclose(Z[:, 4], 0)
    other = rng.normal(0, 1, size=(10, 5)).astype(np.float32)
    assert not np.allclose(s.transform(other).mean(axis=0), 0)


def test_distances_match_naive():
    rng = np.random.default_rng(1)
    Q = rng.normal(size=(7, 6)).astype(np.float32)
    X = rng.normal(size=(9, 6)).astype(np.float32)
    naive = np.sqrt(((Q[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    assert np.allclose(knn.euclidean_distances(Q, X), naive, atol=1e-4)
    cos = 1 - (Q @ X.T) / (np.linalg.norm(Q, axis=1)[:, None] * np.linalg.norm(X, axis=1)[None, :])
    assert np.allclose(knn.cosine_distances(Q, X), cos, atol=1e-5)


def test_one_nn_recovers_training_labels():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 4)).astype(np.float32)
    y = rng.integers(0, 3, size=50)
    assert np.array_equal(knn.knn_predict(X, y, X, k=1), y)


def test_knn_majority_and_tie_break():
    X = np.array([[0.0], [1.0], [2.0], [10.0], [11.0]], dtype=np.float32)
    y = np.array([0, 1, 1, 2, 2])
    q = np.array([[0.9]], dtype=np.float32)
    assert knn.knn_predict(X, y, q, k=3)[0] == 1  # labels of 3 nearest: 1,0,1 -> 1
    # tie: K=2 nearest are labels 1 (dist .1) and 0 (dist .9): tie broken by nearest -> 1
    assert knn.knn_predict(X, y, q, k=2)[0] == 1
    q2 = np.array([[0.4]], dtype=np.float32)
    assert knn.knn_predict(X, y, q2, k=2)[0] == 0  # nearest is label 0 now


def test_knn_against_sklearn_reference():
    try:
        import sklearn.neighbors as sk

        sk.KNeighborsClassifier(n_neighbors=1).fit(np.zeros((2, 2)), [0, 1])
    except ImportError as exc:  # compiled extension blocked / missing on this machine
        pytest.skip(f"sklearn.neighbors unavailable: {exc}")
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 8)).astype(np.float32)
    y = rng.integers(0, 5, size=200)
    Q = rng.normal(size=(40, 8)).astype(np.float32)
    for metric in ("euclidean", "cosine"):
        model = sk.KNeighborsClassifier(n_neighbors=5, metric=metric).fit(X, y)
        ref = model.predict(Q)
        ours = knn.knn_predict(X, y, Q, k=5, metric=metric, chunk=16)
        votes = np.stack([np.bincount(y[i], minlength=5) for i in model.kneighbors(Q, return_distance=False)])
        winners = votes == votes.max(axis=1, keepdims=True)
        untied = winners.sum(axis=1) == 1
        assert untied.sum() >= 10
        assert np.array_equal(ref[untied], ours[untied])  # a clear majority must give the same label
        # sklearn breaks a tie by the smallest label, we by the nearest neighbour: ours must still be a winner
        assert winners[np.arange(len(Q)), ours].all()


def test_metrics():
    y = np.array([0, 0, 1, 1, 2])
    p = np.array([0, 1, 1, 1, 2])
    cm = metrics.confusion_matrix(y, p, 3)
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [0, 0, 1]]
    assert np.isclose(metrics.accuracy(y, p), 0.8)
    f1 = metrics.macro_f1(y, p, 3)
    assert np.isclose(f1, (2 / 3 + 0.8 + 1.0) / 3)
