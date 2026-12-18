"""
K-means clustering written from scratch with NumPy.

This is the "non-trivial algorithm implemented by the team" that the course
asks for. We later compare it with scikit-learn's KMeans to show it works.

The idea of k-means in plain words
----------------------------------
1. Pick k starting points called "centroids" (one per cluster).
2. ASSIGN step: every customer joins the cluster whose centroid is closest.
3. UPDATE step: move each centroid to the average (mean) of its customers.
4. Repeat steps 2 and 3 until the centroids stop moving.

What k-means tries to minimise is called the *inertia* (also "within-cluster
sum of squares", WCSS): the sum of squared distances from each point to its
own centroid. Small inertia = tight clusters.

Because the result depends on where we start, we run the whole thing
`n_init` times with different starting points and keep the best run
(the one with the lowest inertia). Starting points are chosen with
"k-means++", which spreads the first centroids apart.
"""


import numpy as np


class KMeansScratch:
    """A small, readable k-means implementation.

    Parameters
    ----------
    n_clusters : int
        How many clusters (k) to find.
    init : "k-means++" or "random"
        How to pick the starting centroids.
    n_init : int
        How many times to restart with new starting centroids. Best run wins.
    max_iter : int
        Safety limit on the number of assign/update rounds per run.
    tol : float
        Stop when centroids move less than this (total squared movement).
    random_state : int or None
        Seed for the random number generator so results are reproducible.

    After calling ``fit`` these attributes are available:
        cluster_centers_  (k, n_features) array of centroids
        labels_           (n_samples,) cluster number of every point
        inertia_          float, sum of squared distances to own centroid
        n_iter_           int, number of rounds used by the best run
        inertia_history_  list of inertia values per round of the best run
    """

    def __init__(self, n_clusters=3, init="k-means++", n_init=10,
                 max_iter=300, tol=1e-4, random_state=None):
        if n_clusters < 1:
            raise ValueError("n_clusters must be at least 1")
        if init not in ("k-means++", "random"):
            raise ValueError("init must be 'k-means++' or 'random'")
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    # ------------------------------------------------------------------ #
    # Helper functions
    # ------------------------------------------------------------------ #
    @staticmethod
    def _squared_distances(X, centers):
        """Squared Euclidean distance from every point to every centroid.

        Returns an array of shape (n_samples, k).
        Uses broadcasting: X[:, None, :] - centers[None, :, :]
        """
        diff = X[:, None, :] - centers[None, :, :]
        return np.sum(diff ** 2, axis=2)

    def _init_random(self, X, rng):
        """Pick k different customers at random as starting centroids."""
        idx = rng.choice(len(X), size=self.n_clusters, replace=False)
        return X[idx].copy()

    def _init_kmeans_plus_plus(self, X, rng):
        """k-means++ (Arthur & Vassilvitskii, 2007).

        The first centroid is a random point. Every next centroid is picked
        with probability proportional to its squared distance from the
        nearest centroid chosen so far, so far-away points are more likely.
        This usually gives better and more stable results than pure random.
        """
        n = len(X)
        centers = [X[rng.integers(n)]]
        for _ in range(1, self.n_clusters):
            d2 = self._squared_distances(X, np.array(centers)).min(axis=1)
            total = d2.sum()
            if total == 0:              # all points identical to a centroid
                probs = np.full(n, 1.0 / n)
            else:
                probs = d2 / total
            centers.append(X[rng.choice(n, p=probs)])
        return np.array(centers, dtype=float)

    def _single_run(self, X, rng):
        """One full k-means run from one set of starting centroids."""
        if self.init == "k-means++":
            centers = self._init_kmeans_plus_plus(X, rng)
        else:
            centers = self._init_random(X, rng)

        history = []
        for it in range(1, self.max_iter + 1):
            # ASSIGN: each point goes to its nearest centroid
            d2 = self._squared_distances(X, centers)
            labels = d2.argmin(axis=1)
            history.append(float(d2[np.arange(len(X)), labels].sum()))

            # UPDATE: move each centroid to the mean of its points
            new_centers = centers.copy()
            for j in range(self.n_clusters):
                members = X[labels == j]
                if len(members) > 0:
                    new_centers[j] = members.mean(axis=0)
                else:
                    # Empty cluster (can happen with bad starts): restart it
                    # at the point that is currently worst-served.
                    worst = d2.min(axis=1).argmax()
                    new_centers[j] = X[worst]

            shift = np.sum((new_centers - centers) ** 2)
            centers = new_centers
            if shift <= self.tol:
                break

        # final assignment with the final centroids
        d2 = self._squared_distances(X, centers)
        labels = d2.argmin(axis=1)
        inertia = float(d2[np.arange(len(X)), labels].sum())
        history.append(inertia)
        return centers, labels, inertia, it, history

    # ------------------------------------------------------------------ #
    # Public API (same names as scikit-learn so they are easy to compare)
    # ------------------------------------------------------------------ #
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if len(X) < self.n_clusters:
            raise ValueError("Need at least as many points as clusters")
        rng = np.random.default_rng(self.random_state)

        best = None
        self.all_run_inertias_ = []          # handy for the failure-case study
        for _ in range(self.n_init):
            result = self._single_run(X, rng)
            self.all_run_inertias_.append(result[2])
            if best is None or result[2] < best[2]:
                best = result

        (self.cluster_centers_, self.labels_, self.inertia_,
         self.n_iter_, self.inertia_history_) = best
        return self

    def predict(self, X):
        """Put new customers into the nearest existing cluster."""
        X = np.asarray(X, dtype=float)
        return self._squared_distances(X, self.cluster_centers_).argmin(axis=1)

    def fit_predict(self, X):
        return self.fit(X).labels_
