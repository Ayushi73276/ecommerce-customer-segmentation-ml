from data.generate_data import create_ecommerce_dataset
from src.clustering import CustomerSegmentationEngine


def test_segmentation_pipeline():
    df = create_ecommerce_dataset(n_customers=200)
    engine = CustomerSegmentationEngine(n_clusters=4)
    segmented_df = engine.fit(df)

    assert "segment" in segmented_df.columns
    assert len(segmented_df) == 200
    assert engine.silhouette > 0.2

    pred = engine.predict_single(recency_days=5, frequency_orders=25, monetary_spend=50000)
    assert isinstance(pred, str)
    