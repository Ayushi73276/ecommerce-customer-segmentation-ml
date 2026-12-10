import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from src.preprocessing import preprocess_rfm, RFM_FEATURES


class CustomerSegmentationEngine:
    def __init__(self, n_clusters: int = 4, random_state: int = 42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        self.scaler = None
        self.cluster_labels_map = {}
        self.silhouette = 0.0

    def fit(self, df: pd.DataFrame) -> pd.DataFrame:
        scaled_data, self.scaler = preprocess_rfm(df)
        clusters = self.model.fit_predict(scaled_data)
        self.silhouette = round(float(silhouette_score(scaled_data, clusters)), 3)

        result_df = df.copy()
        result_df["cluster_id"] = clusters

        # Assign intuitive business names based on cluster averages
        summary = result_df.groupby("cluster_id")[RFM_FEATURES].mean()
        for cid, row in summary.iterrows():
            if row["monetary_spend"] > 22000 and row["recency_days"] < 30:
                self.cluster_labels_map[cid] = "🏆 VIP Champions"
            elif row["recency_days"] > 80 and row["monetary_spend"] > 7500:
                self.cluster_labels_map[cid] = "⚠️ At-Risk Spenders"
            elif row["frequency_orders"] >= 6 and row["recency_days"] <= 65:
                self.cluster_labels_map[cid] = "💎 Loyal Regulars"
            else:
                self.cluster_labels_map[cid] = "🌱 New / Occasional"

        result_df["segment"] = result_df["cluster_id"].map(self.cluster_labels_map)
        return result_df

    def predict_single(self, recency_days: float, frequency_orders: float, monetary_spend: float) -> str:
        sample = pd.DataFrame([{
            "recency_days": recency_days,
            "frequency_orders": frequency_orders,
            "monetary_spend": monetary_spend
        }])
        scaled_sample, _ = preprocess_rfm(sample, scaler=self.scaler)
        cid = int(self.model.predict(scaled_sample)[0])
        return self.cluster_labels_map.get(cid, f"Cluster {cid}")
    