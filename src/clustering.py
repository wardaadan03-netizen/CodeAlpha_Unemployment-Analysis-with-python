import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib
from typing import Any


class StateClusterAnalyzer:

    def __init__(self, n_clusters: int = 4) -> None:
        self.n_clusters = n_clusters
        self.scaler: Any = StandardScaler()
        self.kmeans: Any = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)

    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:

        required_cols = [
            "Region",
            "Unemployment_Rate",
            "Labour_Participation_Rate",
            "Covid_Period"
        ]

        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        grouped = df.groupby("Region").agg({
            "Unemployment_Rate": ["mean", "std", "max"],
            "Labour_Participation_Rate": "mean"
        })

        # flatten MultiIndex safely
        grouped.columns = [
            "Unemp_Mean",
            "Unemp_Std",
            "Unemp_Max",
            "LPR_Mean"
        ]

        grouped = grouped.fillna(0)

        pre = df[df["Covid_Period"] == "Pre-COVID"].groupby("Region")["Unemployment_Rate"].mean()
        post = df[df["Covid_Period"] == "Post-COVID"].groupby("Region")["Unemployment_Rate"].mean()

        grouped["COVID_Impact"] = (post - pre).fillna(0).reindex(grouped.index, fill_value=0)

        return grouped

    def fit_clusters(self, df: pd.DataFrame) -> pd.DataFrame:

        features = self.prepare_features(df)

        scaled = self.scaler.fit_transform(features)

        clusters = self.kmeans.fit_predict(scaled)
        features = features.copy()
        features["Cluster"] = clusters

        cluster_order = (
            features.groupby("Cluster")["Unemp_Mean"]
            .mean()
            .sort_values(ascending=False)
        )

        labels: dict[int, str] = {}
        for i, cluster_id in enumerate(cluster_order.index):
            if i == 0:
                labels[int(cluster_id)] = "🔴 High Risk"
            elif i == 1:
                labels[int(cluster_id)] = "🟠 Medium Risk"
            elif i == 2:
                labels[int(cluster_id)] = "🟡 Recovering"
            else:
                labels[int(cluster_id)] = "🟢 Stable"

        features["Cluster_Name"] = features["Cluster"].map(labels)

        # safer file saving (still allowed but isolated)
        joblib.dump(self.kmeans, "kmeans.pkl")
        joblib.dump(self.scaler, "scaler.pkl")

        return features