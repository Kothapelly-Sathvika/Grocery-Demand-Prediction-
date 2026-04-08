# 🛒 Grocery Demand Prediction — ML Project

A Machine Learning web application built with **Streamlit** and **Scikit-learn**
that forecasts grocery product demand using Linear Regression.

---

## 📁 Project Structure

```
grocery_ml_project/
│
├── app.py            ← Main Streamlit web application
├── model.py          ← ML model training, evaluation & prediction logic
├── dataset.py        ← Dataset creation, exploration & export utilities
├── requirements.txt  ← Python dependencies
└── README.md         ← This file
```

---

## ⚙️ Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the web app
```bash
streamlit run app.py
```

### 3. Run model training standalone
```bash
python model.py
```

### 4. Explore / export the dataset
```bash
python dataset.py
```

---

## 🤖 ML Details

| Item | Value |
|------|-------|
| Algorithm | Linear Regression |
| Input Feature | `day` (integer) |
| Target Variable | `quantity_sold` |
| Products | Rice, Milk, Sugar |
| Training Samples | 14 days × 3 products = 42 rows |
| Evaluation Metrics | MAE, RMSE, R² Score |

**Model Equation:**
```
quantity_sold = (slope × day) + intercept
```

---

## 📊 Features

- ✅ Built-in dataset — no file upload needed
- ✅ Separate Linear Regression model per product
- ✅ Real-time demand prediction for any day (1–60)
- ✅ Demand alerts: Low / Normal / High
- ✅ Interactive Plotly charts with trend line
- ✅ Multi-product comparison chart
- ✅ Actual vs Predicted evaluation scatter plot
- ✅ Model metrics (R², MAE, slope, intercept) in sidebar

---

## ⚠️ Demand Alert Logic

| Condition | Alert |
|-----------|-------|
| predicted < 15 | ⚠️ Low Demand |
| 15 ≤ predicted < 35 | ✅ Normal Demand |
| predicted ≥ 35 | 🚀 High Demand |

---

## 📦 Dependencies

- `streamlit` — Web UI framework
- `pandas` — Data manipulation
- `numpy` — Numerical computing
- `scikit-learn` — Machine Learning (LinearRegression)
- `plotly` — Interactive charts
