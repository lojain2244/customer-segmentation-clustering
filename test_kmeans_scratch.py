"""Tests for our from-scratch k-means (run with:  pytest -q  or  python test_kmeans_scratch.py)."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from kmeans_scratch import KMeansScratch

Xb, yb = make_blobs(n_samples=300, centers=4, cluster_std=0.5, random_state=0)


def test_finds_obvious_groups():
    ours = KMeansScratch(4, random_state=0).fit(Xb)
    assert adjusted_rand_score(yb, ours.labels_) > 0.95


def test_matches_scikit_learn():
    ours = KMeansScratch(4, random_state=0).fit(Xb)
    theirs = KMeans(4, n_init=10, random_state=0).fit(Xb)
    assert adjusted_rand_score(ours.labels_, theirs.labels_) > 0.999
    assert np.isclose(ours.inertia_, theirs.inertia_, rtol=1e-6)


def test_reproducible_with_same_seed():
    a = KMeansScratch(4, random_state=7).fit_predict(Xb)
    b = KMeansScratch(4, random_state=7).fit_predict(Xb)
    assert np.array_equal(a, b)


def test_inertia_never_goes_up():
    h = np.array(KMeansScratch(4, init="random", n_init=1, random_state=3).fit(Xb).inertia_history_)
    assert np.all(np.diff(h) <= 1e-9)


def test_k_equals_one_is_the_mean():
    assert np.allclose(KMeansScratch(1).fit(Xb).cluster_centers_[0], Xb.mean(axis=0))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("All 5 tests passed")
