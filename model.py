# model.py — Train & evaluate Linear Regression models for each product
# Run standalone: python model.py

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import pickle, os

# ── 1. Dataset ─────────────────────────────────────────────────────────────
def get_dataset():
    data = {
        "day": list(range(1, 15)) * 3,
        "product": (["Rice"] * 14 + ["Milk"] * 14 + ["Sugar"] * 14),
        "quantity_sold": [
            20, 25, 22, 30, 28, 35, 40, 38, 42, 45, 44, 50, 52, 55,
            15, 18, 14, 20, 19, 22, 25, 24, 27, 28, 30, 32, 31, 34,
            10, 12, 11, 15, 13, 17, 20, 19, 22, 24, 23, 26, 28, 30,
        ]
    }
    return pd.DataFrame(data)

# ── 2. Train ───────────────────────────────────────────────────────────────
def train_all(df):
    models, results = {}, []

    for product in df["product"].unique():
        subset = df[df["product"] == product]
        X = subset[["day"]].values
        y = subset["quantity_sold"].values

        model = LinearRegression()
        model.fit(X, y)

        preds = model.predict(X)
        mae   = mean_absolute_error(y, preds)
        mse   = mean_squared_error(y, preds)
        rmse  = np.sqrt(mse)
        r2    = r2_score(y, preds)

        models[product] = model
        results.append({
            "Product":   product,
            "Slope":     round(model.coef_[0], 4),
            "Intercept": round(model.intercept_, 4),
            "MAE":       round(mae, 3),
            "RMSE":      round(rmse, 3),
            "R² Score":  round(r2, 4),
        })

        print(f"[{product}]  slope={model.coef_[0]:.3f}  "
              f"intercept={model.intercept_:.3f}  R²={r2:.4f}")

    return models, pd.DataFrame(results)

# ── 3. Predict ─────────────────────────────────────────────────────────────
def predict(models, product, day):
    if product not in models:
        raise ValueError(f"No model for product: {product}")
    value = float(models[product].predict([[day]])[0])
    value = max(0, round(value, 2))
    if value < 15:
        alert = "⚠️  LOW DEMAND"
    elif value >= 35:
        alert = "🚀  HIGH DEMAND"
    else:
        alert = "✅  NORMAL DEMAND"
    return value, alert

# ── 4. Save / Load models ──────────────────────────────────────────────────
def save_models(models, path="models.pkl"):
    with open(path, "wb") as f:
        pickle.dump(models, f)
    print(f"Models saved → {path}")

def load_models(path="models.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)

# ── Main ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = get_dataset()
    print("=" * 50)
    print("  GROCERY DEMAND — LINEAR REGRESSION TRAINING")
    print("=" * 50)

    models, report = train_all(df)
    print()
    print(report.to_string(index=False))

    save_models(models)

    print("\n--- Sample Predictions ---")
    for product in ["Rice", "Milk", "Sugar"]:
        for day in [10, 20, 30]:
            val, alert = predict(models, product, day)
            print(f"  {product:<6} Day {day:>2} → {val:>6} units  {alert}")
