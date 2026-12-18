# Customer Segmentation with Clustering
EED470 & CSA 311 – Artificial Intelligence, Future University in Egypt (Dr. Nermin Salem)

Customer segmentation on the Mall Customers dataset using k-means (implemented from scratch), hierarchical clustering and DBSCAN.

## Files
| File | What it does |
|---|---|
| `kmeans_scratch.py` | k-means written from scratch with NumPy (k-means++, restarts) |
| `test_kmeans_scratch.py` | 5 tests, including a check against scikit-learn |
| `clustering_methods.py` | choosing k and eps, running and comparing the 4 methods |
| `data_utils.py` | loading and scaling the datasets (copies are in `data/`) |
| `evaluation.py` | metrics, stability, ablation, segment profiles, failure cases |
| `plotting.py` | plotting helpers |
| `make_figures.py` | recreates every figure and result number in the report |
| `app.py` | interactive Streamlit demo |
| `Customer_Segmentation_Clustering.ipynb` | full walkthrough notebook |

## Run
    pip install -r requirements.txt
    pytest -q
    python make_figures.py
    streamlit run app.py

All random seeds are fixed (SEED = 42), so results are identical every run.

## Team
- Sara Mohamed (20223001) – k-means from scratch, hierarchical, DBSCAN, choosing k, method comparison
- Lujain Ahmed (20223168) – data and evaluation, metrics, stability, failure cases, figures, demo

## AI use disclosure
The notebook was built with help from Claude (Anthropic) as a scaffold. Our team reviewed and tested the code, chose the datasets and parameters, ran the experiments, wrote the report and slides, and can explain every part of the code.
