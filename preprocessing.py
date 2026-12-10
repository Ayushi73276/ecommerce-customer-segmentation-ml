import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

RFM_FEATURES = ["recency_days", "frequency_orders", "monetary_spend"]


def validate_rfm_dataframe(df: pd.DataFrame) -> None:
    missing = [col for col in RFM_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required RFM columns: {missing}")


def preprocess_rfm(df: pd.DataFrame, scaler: StandardScaler = None):
    """Applies log transformation and standard scaling to RFM features."""
    validate_rfm_dataframe(df)
    features = df[RFM_FEATURES].copy()

    # Log transform to reduce skew in monetary & frequency values
    features["frequency_orders"] = np.log1p(features["frequency_orders"])
    features["monetary_spend"] = np.log1p(features["monetary_spend"])

    if scaler is None:
        scaler = StandardScaler()
        scaled_array = scaler.fit_transform(features)
    else:
        scaled_array = scaler.transform(features)

    return scaled_array, scaler
