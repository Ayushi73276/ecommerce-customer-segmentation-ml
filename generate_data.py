import numpy as np
import pandas as pd


def create_ecommerce_dataset(n_customers: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Generates a realistic e-commerce customer RFM dataset."""
    np.random.seed(seed)

    # Create 4 distinct natural behavioral profiles
    vip = pd.DataFrame({
        "customer_id": [f"CUST-{1000+i}" for i in range(300)],
        "recency_days": np.random.randint(1, 20, 300),
        "frequency_orders": np.random.randint(15, 45, 300),
        "monetary_spend": np.random.uniform(25000, 85000, 300),
    })

    loyal = pd.DataFrame({
        "customer_id": [f"CUST-{1300+i}" for i in range(350)],
        "recency_days": np.random.randint(15, 55, 350),
        "frequency_orders": np.random.randint(7, 18, 350),
        "monetary_spend": np.random.uniform(10000, 28000, 350),
    })

    at_risk = pd.DataFrame({
        "customer_id": [f"CUST-{1650+i}" for i in range(300)],
        "recency_days": np.random.randint(90, 240, 300),
        "frequency_orders": np.random.randint(4, 12, 300),
        "monetary_spend": np.random.uniform(8000, 24000, 300),
    })

    new_or_low = pd.DataFrame({
        "customer_id": [f"CUST-{1950+i}" for i in range(250)],
        "recency_days": np.random.randint(5, 120, 250),
        "frequency_orders": np.random.randint(1, 5, 250),
        "monetary_spend": np.random.uniform(500, 6500, 250),
    })

    df = pd.concat([vip, loyal, at_risk, new_or_low], ignore_index=True)
    df["monetary_spend"] = df["monetary_spend"].round(2)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)
