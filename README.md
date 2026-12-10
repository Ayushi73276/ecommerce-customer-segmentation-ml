# 🛍️ E-Commerce Customer Segmentation & RFM Analytics Engine

An end-to-end, modular **Unsupervised Machine Learning** application that segments e-commerce customers into actionable marketing personas (**VIP Champions**, **Loyal Regulars**, **At-Risk Spenders**, and **New/Occasional Buyers**) using **Recency, Frequency, and Monetary (RFM)** behavioral metrics.

Structured with production-grade separation of concerns—featuring dedicated modules for synthetic data generation (`data/`), log-scaling preprocessing (`src/preprocessing.py`), K-Means clustering with Silhouette validation (`src/clustering.py`), automated unit tests (`tests/`), and an interactive **Streamlit** dashboard (`app.py`).

## 📂 Project Architecture
```text
ecommerce-customer-segmentation-ml/
├── data/generate_data.py     # Synthetic RFM dataset generator
├── src/preprocessing.py      # Validation, log1p & StandardScaler pipeline
├── src/clustering.py         # K-Means model & persona assignment engine
├── tests/test_pipeline.py    # Automated pytest suite
├── app.py                    # Interactive Streamlit analytics dashboard
└── requirements.txt          # Dependencies
