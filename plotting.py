"""Plot helpers (colour-blind-safe palette + a different marker shape per cluster)."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
NOISE_COLOR = "#9c9c9c"

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "figure.dpi": 100})


def scatter_clusters(P, labels, names=None, centers=None, title="", xlabel="", ylabel="", ax=None):
    labels = np.asarray(labels)
    if ax is None:
        _, ax = plt.subplots(figsize=(8.5, 5))
    for c in sorted(set(labels), key=lambda v: (v == -1, v)):
        m = labels == c
        if c == -1:
            ax.scatter(P[m, 0], P[m, 1], c=NOISE_COLOR, marker="x", s=36, label=f"Noise (n={m.sum()})")
        else:
            name = (names or {}).get(c, f"Cluster {c}")
            ax.scatter(P[m, 0], P[m, 1], c=PALETTE[c % 8], marker=MARKERS[c % 8], s=36,
                       edgecolors="white", linewidths=0.6, label=f"{name} (n={m.sum()})")
    if centers is not None:
        ax.scatter(centers[:, 0], centers[:, 1], s=180, facecolors="none", edgecolors="#191919",
                   linewidths=2, label="Centroids")
    ax.set_title(title, loc="left"); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    return ax


def pca_scatter(X, labels, names=None, title="", ax=None):
    """PCA squashes many features into 2 directions that keep the most variation."""
    pca = PCA(n_components=2, random_state=0).fit(X)
    ev = 100 * pca.explained_variance_ratio_
    return scatter_clusters(pca.transform(X), labels, names, title=title, ax=ax,
                            xlabel=f"PC1 ({ev[0]:.0f}% of variance)",
                            ylabel=f"PC2 ({ev[1]:.0f}% of variance)")
