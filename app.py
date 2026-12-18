"""Interactive demo (Streamlit).

Run:  streamlit run app.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from data_utils import SEED, FEATURES, load_mall, scale_mall
from plotting import scatter_clusters
from kmeans_scratch import KMeansScratch
from clustering_methods import (METHODS, run_method, k_distance, knee_point, default_min_samples,
                                k_selection_table, best_k)
from evaluation import internal_metrics, auto_names, segment_profile

st.set_page_config(page_title="Customer Segmentation", layout="wide")
st.title("Customer Segmentation with Clustering")
st.caption("EED470 / CSA 311 – k-means (written from scratch), hierarchical clustering and DBSCAN on Mall Customers")


@st.cache_data
def get_data():
    mall = load_mall()
    X, scaler = scale_mall(mall)
    K = best_k(k_selection_table(X))
    eps = knee_point(k_distance(X, default_min_samples(X)))
    return mall, X, scaler, K, eps


mall, X, scaler, K, EPS = get_data()
raw2 = mall[FEATURES].to_numpy()
MIN_S = default_min_samples(X)

tab_explore, tab_predict = st.tabs(["Explore the clusters", "Which segment is a new customer?"])

with tab_explore:
    c1, c2, c3 = st.columns(3)
    method = c1.selectbox("Method", METHODS, index=0)
    k = c2.slider("k (number of clusters)", 2, 10, K)
    eps = c3.slider("eps (DBSCAN only)", 0.05, 1.5, float(round(EPS, 2)), 0.05)

    labels, _, secs = run_method(method, X, k=k, eps=eps, min_samples=MIN_S)
    m = internal_metrics(X, labels)
    a, b, c, d, e = st.columns(5)
    a.metric("Clusters", m["n_clusters"])
    b.metric("Silhouette", "n/a" if m["silhouette"] != m["silhouette"] else f"{m['silhouette']:.3f}")
    c.metric("Davies-Bouldin", "n/a" if m["davies_bouldin"] != m["davies_bouldin"] else f"{m['davies_bouldin']:.3f}")
    d.metric("Noise", f"{m['noise_%']}%")
    e.metric("Runtime", f"{1000 * secs:.1f} ms")

    fig, ax = plt.subplots(figsize=(9, 5))
    scatter_clusters(raw2, labels, auto_names(mall, labels, FEATURES), title=method,
                     xlabel=FEATURES[0], ylabel=FEATURES[1], ax=ax)
    st.pyplot(fig)

with tab_predict:
    st.write("Uses our own k-means (k = %d) to place a new customer in a segment." % K)
    model = KMeansScratch(K, random_state=SEED).fit(X)
    names = auto_names(mall, model.labels_, FEATURES)
    income = st.slider("Annual income (k$)", 10, 140, 60)
    spend = st.slider("Spending score (1-100)", 1, 100, 50)
    seg = int(model.predict(scaler.transform([[income, spend]]))[0])
    st.success(f"Segment {seg}: **{names[seg]}**")
    st.dataframe(segment_profile(mall, model.labels_, names))

st.info("Segments are for understanding shopping behaviour, not for judging or excluding individuals. "
        "See the report (ethics and limitations).")
