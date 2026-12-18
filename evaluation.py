"""Metrics, stability checks, segment profiles and the failure-case studies.

Needs kmeans_scratch.py (Sara) for the experiments that re-run our k-means.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)
from sklearn.preprocessing import StandardScaler

from data_utils import SEED, FEATURES
from kmeans_scratch import KMeansScratch


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def internal_metrics(X, labels):
    """Silhouette (higher better), Davies-Bouldin (lower better), Calinski-Harabasz (higher better).

    DBSCAN noise points (label -1) are left out of the scores; the noise share is reported separately.
    """
    labels = np.asarray(labels)
    mask = labels != -1
    n = len(set(labels[mask]))
    out = {"n_clusters": n, "noise_%": round(100 * (1 - mask.mean()), 1)}
    if n < 2:
        return {**out, "silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    return {**out,
            "silhouette": silhouette_score(X[mask], labels[mask]),
            "davies_bouldin": davies_bouldin_score(X[mask], labels[mask]),
            "calinski_harabasz": calinski_harabasz_score(X[mask], labels[mask])}


# ----------------------------------------------------------------------
# Stability and ablation
# ----------------------------------------------------------------------
def stability(X, k, n_seeds=10, n_init=10, init="k-means++"):
    """Run k-means with different seeds and see how much the answers agree (ARI)."""
    runs = [KMeansScratch(k, n_init=n_init, init=init, random_state=s).fit(X) for s in range(n_seeds)]
    aris = [adjusted_rand_score(runs[i].labels_, runs[j].labels_)
            for i in range(n_seeds) for j in range(i + 1, n_seeds)]
    return {"mean ARI": np.mean(aris), "worst ARI": np.min(aris),
            "best inertia": min(r.inertia_ for r in runs), "worst inertia": max(r.inertia_ for r in runs)}


def age_ablation(mall):
    """Ablation: what happens to the best k and the silhouette if Age is added as a feature?"""
    from clustering_methods import k_selection_table, best_k      # imported here to avoid a circular import
    X_age = StandardScaler().fit_transform(mall[["Age"] + FEATURES])
    t = k_selection_table(X_age)
    return best_k(t), float(t["silhouette"].max()), t


# ----------------------------------------------------------------------
# Segment names and profiles
# ----------------------------------------------------------------------
NAME_SUGGESTIONS = {
    "High income · High spending": "Premium shoppers",
    "High income · Low spending": "Careful high earners",
    "Low income · High spending": "Enthusiastic budget shoppers",
    "Low income · Low spending": "Budget-conscious",
    "Average": "Mainstream middle",
}
SHORT = {"Annual Income (k$)": "income", "Spending Score (1-100)": "spending"}


def auto_names(df, labels, features, threshold=0.5):
    """Name each cluster from how far its averages are from the overall average."""
    d = df[features].astype(float)
    mu, sd = d.mean(), d.std()
    names = {}
    labels = np.asarray(labels)
    for c in sorted(set(labels)):
        if c == -1:
            names[c] = "Noise / outliers"
            continue
        z = (d[labels == c].mean() - mu) / sd
        parts = [("High " if z[f] > 0 else "Low ") + SHORT.get(f, f.lower())
                 for f in features if abs(z[f]) >= threshold]
        key = " · ".join(parts) if parts else "Average"
        names[c] = NAME_SUGGESTIONS.get(key, key)
    return names


def segment_profile(mall, labels, names):
    """Size, average income / spending / age and % female for every segment."""
    prof = mall.assign(cluster=labels).groupby("cluster").agg(
        size=("CustomerID", "size"), income=("Annual Income (k$)", "mean"),
        spending=("Spending Score (1-100)", "mean"), age=("Age", "mean"),
        female_pct=("Gender", lambda s: 100 * (s == "Female").mean())).round(1)
    prof.insert(0, "name", [names[c] for c in prof.index])
    prof["share_%"] = (100 * prof["size"] / len(mall)).round(1)
    return prof


# ----------------------------------------------------------------------
# Failure-case studies (the brief asks for at least three)
# ----------------------------------------------------------------------
def failure_unlucky_start(X, k, n_runs=30):
    """Failure 1: a single random start can end in a bad local minimum."""
    runs = [KMeansScratch(k, init="random", n_init=1, random_state=s).fit(X) for s in range(n_runs)]
    inert = np.array([r.inertia_ for r in runs])
    n_bad = int((inert > 1.05 * inert.min()).sum())
    return runs[int(inert.argmax())], inert, n_bad


def failure_moons():
    """Failure 2: k-means cannot separate curved shapes; DBSCAN can."""
    Xm, ym = make_moons(n_samples=400, noise=0.06, random_state=SEED)
    Xm = StandardScaler().fit_transform(Xm)
    lab_km = KMeansScratch(2, random_state=SEED).fit_predict(Xm)
    lab_db = DBSCAN(eps=0.3, min_samples=5).fit_predict(Xm)
    table = pd.DataFrame(
        {"ARI vs truth": [adjusted_rand_score(ym, lab_km), adjusted_rand_score(ym, lab_db)],
         "silhouette": [silhouette_score(Xm, lab_km),
                        silhouette_score(Xm[lab_db != -1], lab_db[lab_db != -1])]},
        index=["k-means", "DBSCAN"])
    return Xm, lab_km, lab_db, table


def failure_eps_sensitivity(X, eps_values=(0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0), min_samples=5):
    """Failure 3: DBSCAN results change a lot with eps."""
    rows = [{"eps": e, **internal_metrics(X, DBSCAN(eps=e, min_samples=min_samples).fit_predict(X))}
            for e in eps_values]
    return pd.DataFrame(rows)[["eps", "n_clusters", "noise_%", "silhouette"]]


def failure_random_noise(X_real_labels_score, k=5, n=200):
    """Failure 4: k-means finds 'segments' even in random points (silhouette alone is not proof)."""
    U = np.random.default_rng(SEED).uniform(size=(n, 2))
    lab_u = KMeansScratch(k, random_state=SEED).fit_predict(U)
    return U, lab_u, float(silhouette_score(U, lab_u))


def failure_no_scaling(wholesale, Xw, w_features):
    """Failure 5: without log + scaling, one big feature dominates the distance."""
    raw_w = wholesale[w_features].astype(float).to_numpy()
    var = raw_w.var(axis=0)
    share = {f: round(float(v), 1) for f, v in zip(w_features, 100 * var / var.sum())}
    lab_bad = KMeansScratch(2, random_state=SEED).fit_predict(raw_w)
    lab_good = KMeansScratch(2, random_state=SEED).fit_predict(Xw)
    table = pd.DataFrame({
        "cluster sizes": [np.bincount(lab_bad).tolist(), np.bincount(lab_good).tolist()],
        "ARI vs hidden Channel": [adjusted_rand_score(wholesale["Channel"], lab_bad),
                                  adjusted_rand_score(wholesale["Channel"], lab_good)]},
        index=["raw money values", "log + standardised"])
    return share, table
