# dataset.py — Dataset creation, exploration, and export utilities

import pandas as pd
import numpy as np

# ── Create Dataset ──────────────────────────────────────────────────────────
def create_dataset():
    """
    Returns a DataFrame with 14 days of sales data
    for three products: Rice, Milk, Sugar.
    """
    data = {
        "day": list(range(1, 15)) * 3,
        "product": (["Rice"] * 14 + ["Milk"] * 14 + ["Sugar"] * 14),
        "quantity_sold": [
            # Rice  — faster growth trend
            20, 25, 22, 30, 28, 35, 40, 38, 42, 45, 44, 50, 52, 55,
            # Milk  — moderate growth trend
            15, 18, 14, 20, 19, 22, 25, 24, 27, 28, 30, 32, 31, 34,
            # Sugar — slower growth trend
            10, 12, 11, 15, 13, 17, 20, 19, 22, 24, 23, 26, 28, 30,
        ]
    }
    return pd.DataFrame(data)


# ── Explore ─────────────────────────────────────────────────────────────────
def explore(df):
    print("=" * 50)
    print("  DATASET OVERVIEW")
    print("=" * 50)
    print(f"Shape     : {df.shape}")
    print(f"Columns   : {list(df.columns)}")
    print(f"Products  : {df['product'].unique().tolist()}")
    print()
    print(df.groupby("product")["quantity_sold"].describe().round(2))
    print()
    print("First 10 rows:")
    print(df.head(10).to_string(index=False))


# ── Export ───────────────────────────────────────────────────────────────────
def export_csv(df, path="grocery_data.csv"):
    df.to_csv(path, index=False)
    print(f"Dataset exported → {path}")


# ── Add noise (data augmentation) ───────────────────────────────────────────
def augment(df, seed=42):
    """Add small random noise to simulate real-world variability."""
    np.random.seed(seed)
    df = df.copy()
    noise = np.random.randint(-3, 4, size=len(df))
    df["quantity_sold"] = (df["quantity_sold"] + noise).clip(lower=0)
    return df


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = create_dataset()
    explore(df)
    export_csv(df)

    print("\n--- Augmented Sample ---")
    aug = augment(df)
    print(aug.head(7).to_string(index=False))
