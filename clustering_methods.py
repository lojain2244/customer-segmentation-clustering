"""Choosing k, running the clustering methods and comparing them.

Methods compared (same data, same k):
  - k-means (ours)    -> kmeans_scratch.KMeansScratch  (written by the team)
  - k-means (sklearn) -> baseline, used to check our implementation
  - hierarchical      -> sklearn AgglomerativeClustering (Ward linkage)
  - DBSCAN            -> sklearn DBSCAN, eps chosen from the k-distance plot

Uses internal_metrics() from evaluation.py and SEED from data_utils.py.
"""
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

from data_utils import SEED
from evaluation import internal_metrics
from kmeans_scratch import KMeansScratch

METHODS = ["k-means (ours)", "k-means (sklearn)", "hierarchical", "dbscan"]


# ----------------------------------------------------------------------
# Choosing k (k-means / hierarchical)
# ----------------------------------------------------------------------
def k_selection_table(X, ks=range(2, 11)):
    """Inertia (elbow) + silhouette / Davies-Bouldin / Calinski-Harabasz for each k."""
    rows = []
    for k in ks:
        km = KMeansScratch(k, n_init=10, random_state=SEED).fit(X)
        rows.append({"k": k, "inertia": km.inertia_, **internal_metrics(X, km.labels_)})
    return pd.DataFrame(rows).drop(columns=["noise_%"])


def best_k(table):
    """k with the highest silhouette score."""
    return int(table.loc[table["silhouette"].idxmax(), "k"])


# ----------------------------------------------------------------------
# Choosing eps (DBSCAN)
# ----------------------------------------------------------------------
def k_distance(X, min_samples):
    """Sorted distance of every point to its min_samples-th neighbour."""
    dist, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
    return np.sort(dist[:, -1])


def knee_point(values):
    """The value farthest from the straight line joining the first and last value."""
    y = np.asarray(values)
    x = np.linspace(0, 1, len(y))
    yn = (y - y.min()) / (y.max() - y.min() + 1e-12)
    return float(y[np.argmax(np.abs(yn - x))])


def default_min_samples(X):
    """Rule of thumb: 2 x number of features (+1)."""
    return 2 * X.shape[1] + 1


# ----------------------------------------------------------------------
# Running and comparing methods
# ----------------------------------------------------------------------
def run_method(name, X, k=5, eps=0.5, min_samples=5, seed=SEED):
    """Fit one method. Returns (labels, fitted model, seconds)."""
    t = time.perf_counter()
    if name == "k-means (ours)":
        model = KMeansScratch(k, n_init=10, random_state=seed).fit(X)
    elif name == "k-means (sklearn)":
        model = KMeans(k, n_init=10, random_state=seed).fit(X)
    elif name == "hierarchical":
        model = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X)
    elif name == "dbscan":
        model = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
    else:
        raise ValueError(f"unknown method: {name}")
    return model.labels_, model, time.perf_counter() - t


def compare_methods(X, k, eps, min_samples):
    """Run all four methods.

    Returns (results table, ARI agreement matrix, labelings dict, models dict).
    DBSCAN scores exclude its noise points (see internal_metrics).
    """
    rows, labelings, models = [], {}, {}
    for m in METHODS:
        labels, model, secs = run_method(m, X, k=k, eps=eps, min_samples=min_samples)
        labelings[m], models[m] = labels, model
        rows.append({"method": m, "runtime_ms": 1000 * secs, **internal_metrics(X, labels),
                     "inertia": getattr(model, "inertia_", np.nan)})
    ari = pd.DataFrame(
        [[adjusted_rand_score(labelings[a], labelings[b]) for b in METHODS] for a in METHODS],
        index=METHODS, columns=METHODS)
    return pd.DataFrame(rows).set_index("method"), ari, labelings, models
