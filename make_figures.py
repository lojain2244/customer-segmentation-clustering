"""Re-creates every figure and key number used in the report.

Run:  python make_figures.py
Output: PNG files in figures/ and a summary in figures/results.txt
"""
import io
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.metrics import adjusted_rand_score, silhouette_score

from data_utils import (SEED, FEATURES, W_FEATURES, load_mall, load_wholesale,
                        scale_mall, scale_wholesale)
from plotting import PALETTE, scatter_clusters, pca_scatter
from kmeans_scratch import KMeansScratch
from clustering_methods import (k_selection_table, best_k, k_distance, knee_point,
                                default_min_samples, compare_methods, METHODS)
import evaluation as ev

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
np.random.seed(SEED)
log = io.StringIO()


def say(*a):
    print(*a)
    print(*a, file=log)


def save(name):
    plt.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close("all")


def plot_k_selection(table, chosen_k, name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col, title in [(axes[0], "inertia", "Elbow method: look for the bend"),
                           (axes[1], "silhouette", "Silhouette: higher is better")]:
        ax.plot(table["k"], table[col], marker="o", markersize=8, color=PALETTE[0], markeredgecolor="white")
        ax.axvline(chosen_k, color="#666666", linestyle="--", linewidth=1)
        ax.set_title(title, loc="left"); ax.set_xlabel("Number of clusters k"); ax.set_ylabel(col)
        ax.set_xticks(table["k"])
    plt.tight_layout(); save(name)


# ---------------------------------------------------------------- data
mall, wholesale = load_mall(), load_wholesale()
X, scaler = scale_mall(mall)
say("Mall:", mall.shape, " Wholesale:", wholesale.shape, " Missing:", int(mall.isna().sum().sum()))

fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
for ax, col in zip(axes, ["Age", "Annual Income (k$)", "Spending Score (1-100)"]):
    ax.hist(mall[col], bins=20, color=PALETTE[0], edgecolor="white"); ax.set_title(col, loc="left")
plt.tight_layout(); save("01_distributions.png")

plt.figure(figsize=(6, 4.5))
plt.scatter(mall[FEATURES[0]], mall[FEATURES[1]], color=PALETTE[0], edgecolor="white")
plt.xlabel(FEATURES[0]); plt.ylabel(FEATURES[1]); plt.title("Raw data", loc="left"); save("02_raw_scatter.png")

# ---------------------------------------------------------------- choosing k / eps
table = k_selection_table(X); K = best_k(table)
say(f"Best silhouette at k = {K}"); say(table.round(3).to_string())
plot_k_selection(table, K, "03_choose_k.png")

MIN_S = default_min_samples(X)
kd = k_distance(X, MIN_S); EPS = knee_point(kd)
plt.figure(figsize=(6, 3.5)); plt.plot(kd, color=PALETTE[0]); plt.axhline(EPS, color="#666666", linestyle="--")
plt.title(f"k-distance plot: eps at the knee ≈ {EPS:.2f}", loc="left")
plt.xlabel("Customers sorted by distance"); plt.ylabel(f"Distance to {MIN_S}th neighbour"); save("04_k_distance.png")

km_demo = KMeansScratch(5, init="random", n_init=1, random_state=1).fit(X)
plt.figure(figsize=(6, 3.5)); plt.plot(km_demo.inertia_history_, marker="o", color=PALETTE[0])
plt.xlabel("Round (assign + update)"); plt.ylabel("Inertia")
plt.title("Our k-means converging (one random start)", loc="left"); save("05_convergence.png")

# ---------------------------------------------------------------- method comparison
results, ari, labelings, models = compare_methods(X, K, EPS, MIN_S)
say("\nMethod comparison:"); say(results.round(3).to_string())
say("\nARI between methods:"); say(ari.round(3).to_string())
results.round(3).to_csv(OUT / "method_comparison.csv")

raw2 = mall[FEATURES].to_numpy()
centers = scaler.inverse_transform(models["k-means (ours)"].cluster_centers_)
fig, axes = plt.subplots(1, 3, figsize=(20, 5))
scatter_clusters(raw2, labelings["k-means (ours)"], centers=centers, title=f"k-means (ours), k = {K}",
                 xlabel=FEATURES[0], ylabel=FEATURES[1], ax=axes[0])
scatter_clusters(raw2, labelings["hierarchical"], title="Hierarchical (Ward)", xlabel=FEATURES[0], ax=axes[1])
scatter_clusters(raw2, labelings["dbscan"], title=f"DBSCAN (eps={EPS:.2f})", xlabel=FEATURES[0], ax=axes[2])
plt.tight_layout(); save("06_methods_side_by_side.png")

Z = linkage(X, method="ward")
plt.figure(figsize=(11, 4))
dendrogram(Z, no_labels=True, truncate_mode="lastp", p=40, color_threshold=Z[-(K - 1), 2] - 1e-9,
           above_threshold_color="#bbbbbb")
plt.title(f"Hierarchical clustering dendrogram (cutting the tree gives {K} groups)", loc="left")
plt.ylabel("Merge distance"); save("07_dendrogram.png")

# ---------------------------------------------------------------- stability + ablation
stab = pd.DataFrame({"k-means++, 10 restarts": ev.stability(X, K),
                     "random start, 1 run": ev.stability(X, K, n_init=1, init="random")}).T
say("\nStability:"); say(stab.round(3).to_string())
k_age, sil_age, _ = ev.age_ablation(mall)
say(f"\nWith Age added: best k = {k_age}, silhouette {sil_age:.3f} (without Age: {table.silhouette.max():.3f})")

# ---------------------------------------------------------------- segments
labels = labelings["k-means (ours)"]
names = ev.auto_names(mall, labels, FEATURES)
prof = ev.segment_profile(mall, labels, names)
say("\nSegment profiles:"); say(prof.to_string())
prof.to_csv(OUT / "segment_profiles.csv")

z = (mall[FEATURES].groupby(labels).mean() - mall[FEATURES].mean()) / mall[FEATURES].std()
fig, ax = plt.subplots(figsize=(7, 4))
im = ax.imshow(z.values, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
ax.set_xticks(range(len(FEATURES)), FEATURES); ax.set_yticks(range(len(z)), [names[c] for c in z.index])
for i in range(z.shape[0]):
    for j in range(z.shape[1]):
        ax.text(j, i, f"{z.values[i, j]:+.1f}", ha="center", va="center",
                color="white" if abs(z.values[i, j]) > 1.2 else "black")
ax.grid(False); plt.colorbar(im); ax.set_title("Cluster profiles (z-score vs. average customer)", loc="left")
save("08_profile_heatmap.png")
scatter_clusters(raw2, labels, names, centers=centers, title="The five customer segments",
                 xlabel=FEATURES[0], ylabel=FEATURES[1]); save("09_segments.png")

# ---------------------------------------------------------------- second dataset
Xw = scale_wholesale(wholesale)
table_w = k_selection_table(Xw); K_W = best_k(table_w)
plot_k_selection(table_w, K_W, "10_wholesale_choose_k.png")
ms_w = default_min_samples(Xw); eps_w = knee_point(k_distance(Xw, ms_w))
res_w, _, lab_w, _ = compare_methods(Xw, K_W, eps_w, ms_w)
res_w["ARI vs hidden Channel"] = [adjusted_rand_score(wholesale["Channel"], lab_w[m]) for m in METHODS]
say(f"\nWholesale (best k = {K_W}):"); say(res_w.round(3).to_string())
fig, axes = plt.subplots(1, 2, figsize=(17, 5))
pca_scatter(Xw, lab_w["k-means (ours)"], title=f"Wholesale: k-means (ours), k = {K_W}, on PCA", ax=axes[0])
pca_scatter(Xw, (wholesale["Channel"] == "Retail").astype(int).to_numpy(),
            names={0: "Horeca (true channel)", 1: "Retail (true channel)"},
            title="The hidden Channel column, for comparison", ax=axes[1])
plt.tight_layout(); save("11_wholesale_pca.png")

# ---------------------------------------------------------------- failure cases
worst, inert, n_bad = ev.failure_unlucky_start(X, K)
say(f"\nFailure 1 (unlucky start): best inertia {inert.min():.1f}, worst {inert.max():.1f}; "
    f"{n_bad} of 30 runs at least 5% worse")
scatter_clusters(raw2, worst.labels_, title=f"FAIL: unlucky start (inertia {inert.max():.0f} vs best {inert.min():.0f})",
                 xlabel=FEATURES[0], ylabel=FEATURES[1]); save("12_fail_unlucky_start.png")

Xm, lab_km, lab_db, t_moons = ev.failure_moons()
say("\nFailure 2 (moons):"); say(t_moons.round(3).to_string())
fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
scatter_clusters(Xm, lab_km, title="FAIL: k-means cuts the moons with a straight line", ax=axes[0])
scatter_clusters(Xm, lab_db, title="DBSCAN follows the curved shapes", ax=axes[1])
plt.tight_layout(); save("13_fail_moons.png")

t_eps = ev.failure_eps_sensitivity(X)
say("\nFailure 3 (DBSCAN eps sensitivity):"); say(t_eps.round(3).to_string())

U, lab_u, sil_u = ev.failure_random_noise(None)
say(f"\nFailure 4 (random noise): silhouette {sil_u:.3f} vs Mall data {silhouette_score(X, labels):.3f}")
scatter_clusters(U, lab_u, title="FAIL: five 'segments' found in random points"); save("14_fail_random_noise.png")

share, t_scale = ev.failure_no_scaling(wholesale, Xw, W_FEATURES)
say("\nFailure 5 (no scaling): variance share without scaling (%):", share); say(t_scale.round(3).to_string())

(OUT / "results.txt").write_text(log.getvalue(), encoding="utf-8")
print("\nDone. Figures saved in", OUT)
