"""Store-similarity / temporal-embedding feature ("embeddings sim-scoring" candidate C): cluster stores by
their historical weekly-sales shape (normalized DOW profile + promo-response ratio), k-means, and add each
store's cluster id + distance to its centroid as features.

Leakage-safe by construction: the clustering is fit ONCE, using only `dev_train` (which by this project's
holdout design already ends at/before the cutoff), then applied unchanged to both dev_train and dev_hold --
the same "fit at/before cutoff, broadcast" pattern as every other frozen-origin feature here. Kept simple per
instructions: one clustering for the whole ablation run, not a per-row expanding version (store weekly-sales
shape changes slowly, so a single fit over the training window is a reasonable approximation).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_store_profiles(dev_train: pd.DataFrame) -> pd.DataFrame:
    """Per-store (n_stores, 8) profile: 7 DOW sales ratios (vs. the store's own mean) + 1 promo-lift ratio."""
    store_mean = dev_train.groupby("Store")["Sales"].mean()
    dow_mean = dev_train.pivot_table(index="Store", columns="DayOfWeek", values="Sales", aggfunc="mean")
    dow_profile = dow_mean.div(store_mean, axis=0)
    dow_profile.columns = [f"DowRatio{int(c)}" for c in dow_profile.columns]

    promo_mean = dev_train.groupby(["Store", "Promo"])["Sales"].mean().unstack("Promo")
    promo_lift = (promo_mean.get(1) / promo_mean.get(0)).rename("PromoLift")

    profile = dow_profile.join(promo_lift)
    profile = profile.fillna(profile.mean(numeric_only=True))
    return profile


def fit_store_clusters(profile: pd.DataFrame, k: int = 12, seed: int = 42) -> pd.DataFrame:
    """(Store,) -> StoreCluster (int category), StoreClusterDistance (float, distance to its own centroid)."""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    x = StandardScaler().fit_transform(profile.to_numpy())
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = km.fit_predict(x)
    distances = km.transform(x)
    own_distance = distances[np.arange(len(labels)), labels]
    return pd.DataFrame({"Store": profile.index, "StoreCluster": labels.astype("int16"),
                         "StoreClusterDistance": own_distance.astype("float32")})


def add_store_cluster_features(df: pd.DataFrame, cluster_table: pd.DataFrame) -> pd.DataFrame:
    return df.merge(cluster_table, on="Store", how="left", validate="many_to_one")


STORE_CLUSTER_FEATURE_COLUMNS = ["StoreCluster", "StoreClusterDistance"]
