import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from data.generate_data import create_ecommerce_dataset
from src.clustering import CustomerSegmentationEngine

st.set_page_config(page_title="Customer Segmentation RFM Engine", page_icon="🛍️", layout="wide")


@st.cache_resource
def load_segmentation_engine(n_customers: int):
    df = create_ecommerce_dataset(n_customers=n_customers)
    engine = CustomerSegmentationEngine(n_clusters=4)
    segmented_df = engine.fit(df)
    return engine, segmented_df


st.title("🛍️ E-Commerce Customer Segmentation & RFM Engine")
st.write("Modular **Unsupervised Machine Learning** pipeline grouping customers into actionable marketing segments using **Recency, Frequency, and Monetary (RFM)** metrics.")

engine, segmented_df = load_segmentation_engine(1200)

# KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Customers", f"{len(segmented_df):,}")
k2.metric("Clustering Silhouette Score", f"{engine.silhouette}", "Well-Separated")
k3.metric("Avg Customer Spend", f"₹ {segmented_df['monetary_spend'].mean():,.0f}")
k4.metric("Active Segments", "4 Personas")

st.divider()

tab1, tab2, tab3 = st.tabs(["📊 Segment Analytics", "🎯 Classify Single Customer", "📂 Upload Custom CSV"])

with tab1:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.subheader("Recency vs. Monetary Spend Clusters")
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for seg, group in segmented_df.groupby("segment"):
            ax.scatter(group["recency_days"], group["monetary_spend"], label=seg, alpha=0.7, s=30)
        ax.set_xlabel("Recency (Days Since Last Order)")
        ax.set_ylabel("Total Monetary Spend (₹)")
        ax.legend()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        st.pyplot(fig)

    with c2:
        st.subheader("Segment Breakdown & Action Plan")
        summary_table = segmented_df.groupby("segment").agg(
            Customers=("customer_id", "count"),
            Avg_Recency_Days=("recency_days", "mean"),
            Avg_Orders=("frequency_orders", "mean"),
            Avg_Spend_INR=("monetary_spend", "mean")
        ).round(1)
        st.dataframe(summary_table, use_container_width=True)

with tab2:
    st.subheader("Predict Segment for a New Customer")
    s1, s2, s3 = st.columns(3)
    rec = s1.slider("Days Since Last Order (Recency)", 1, 250, 12)
    freq = s2.slider("Total Orders Placed (Frequency)", 1, 50, 18)
    mon = s3.number_input("Total Amount Spent (₹ Monetary)", 500, 100000, 32000, step=500)

    if st.button("Assign Customer Segment 🚀", use_container_width=True):
        label = engine.predict_single(rec, freq, mon)
        st.success(f"Assigned Marketing Persona: **{label}**")

with tab3:
    st.write("Upload any CSV with columns: `recency_days`, `frequency_orders`, `monetary_spend`")
    up_file = st.file_uploader("Upload Customer CSV", type=["csv"])
    if up_file is not None:
        user_df = pd.read_csv(up_file)
        user_df["Assigned_Segment"] = [
            engine.predict_single(r.recency_days, r.frequency_orders, r.monetary_spend)
            for r in user_df.itertuples()
        ]
        st.dataframe(user_df, use_container_width=True)
        