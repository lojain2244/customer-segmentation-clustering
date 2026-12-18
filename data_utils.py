"""Loading and scaling the two datasets.

Mall Customers   (200 rows)  - main dataset: income + spending score
Wholesale        (440 rows)  - second dataset: yearly spending per product category

The CSV files are also stored in data/ so everything runs offline.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

SEED = 42                      # one fixed seed everywhere = same results every run

DATA_DIR = Path(__file__).parent / "data"
MALL_URL = ("https://raw.githubusercontent.com/SteffiPeTaffy/machineLearningAZ/master/"
            "Machine%20Learning%20A-Z%20Template%20Folder/Part%204%20-%20Clustering/"
            "Section%2024%20-%20K-Means%20Clustering/Mall_Customers.csv")
WHOLESALE_URL = "https://raw.githubusercontent.com/pycaret/datasets/main/data/common/wholesale.csv"

FEATURES = ["Annual Income (k$)", "Spending Score (1-100)"]
W_FEATURES = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]


def _read(local_name, url):
    """Read the local copy if it exists, otherwise download it."""
    local = DATA_DIR / local_name
    if local.exists():
        return pd.read_csv(local, encoding="utf-8-sig")
    return pd.read_csv(url, encoding="utf-8-sig")


def load_mall():
    mall = _read("Mall_Customers.csv", MALL_URL)
    return mall.rename(columns={"Genre": "Gender"})        # typo in the original file


def load_wholesale():
    w = _read("wholesale.csv", WHOLESALE_URL)
    w["Channel"] = w["Channel"].map({1: "Horeca", 2: "Retail"})   # Horeca = hotel/restaurant/cafe
    w["Region"] = w["Region"].map({1: "Lisbon", 2: "Oporto", 3: "Other"})
    return w


def scale_mall(mall, features=FEATURES):
    """Standardise (mean 0, std 1) so income and spending count equally.

    Returns (X, scaler). Keep the scaler to transform new customers later.
    """
    scaler = StandardScaler()
    X = scaler.fit_transform(mall[features].astype(float).to_numpy())
    return X, scaler


def scale_wholesale(wholesale, features=W_FEATURES):
    """Wholesale spending is very skewed, so take log(1+x) first, then standardise."""
    return StandardScaler().fit_transform(np.log1p(wholesale[features].astype(float)))
