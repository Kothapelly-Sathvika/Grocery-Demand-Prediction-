import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import plotly.graph_objects as go
import plotly.express as px

# ── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Grocery Demand Prediction",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=Nunito:wght@300;400;600&display=swap');

html, body, [class*="css"] { font-family: 'Nunito', sans-serif; }

.big-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(90deg, #ff6b35, #f7c59f);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0;
}

.sub-title {
    color: #888;
    font-size: 1rem;
    font-weight: 300;
    margin-top: 0;
    margin-bottom: 1.5rem;
}

.card {
    background: #1e1e2e;
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    border: 1px solid #2e2e42;
    margin-bottom: 1rem;
}

.card-title {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    color: #666;
    margin-bottom: 0.4rem;
}

.card-value {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    color: #ff6b35;
}

.badge-low    { background:#3d1a1a; color:#ff6b6b; padding:0.4rem 1rem; border-radius:20px; font-size:0.9rem; font-weight:600; }
.badge-high   { background:#1a3d2a; color:#6bffb0; padding:0.4rem 1rem; border-radius:20px; font-size:0.9rem; font-weight:600; }
.badge-normal { background:#2a2a1a; color:#ffd96b; padding:0.4rem 1rem; border-radius:20px; font-size:0.9rem; font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# 1. BUILT-IN DATASET
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data
def load_data():
    data = {
        "day": list(range(1, 15)) * 3,
        "product": (["Rice"] * 14 + ["Milk"] * 14 + ["Sugar"] * 14),
        "quantity_sold": [
            # Rice
            20, 25, 22, 30, 28, 35, 40, 38, 42, 45, 44, 50, 52, 55,
            # Milk
            15, 18, 14, 20, 19, 22, 25, 24, 27, 28, 30, 32, 31, 34,
            # Sugar
            10, 12, 11, 15, 13, 17, 20, 19, 22, 24, 23, 26, 28, 30,
        ]
    }
    return pd.DataFrame(data)

df = load_data()

# ══════════════════════════════════════════════════════════════════════════════
# 2. TRAIN ML MODELS (one per product)
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def train_models(dataframe):
    models, metrics = {}, {}
    for product in dataframe["product"].unique():
        sub = dataframe[dataframe["product"] == product]
        X = sub[["day"]].values
        y = sub["quantity_sold"].values
        m = LinearRegression()
        m.fit(X, y)
        preds = m.predict(X)
        models[product] = m
        metrics[product] = {
            "mae":  round(mean_absolute_error(y, preds), 2),
            "r2":   round(r2_score(y, preds), 4),
            "slope": round(m.coef_[0], 3),
            "intercept": round(m.intercept_, 3),
        }
    return models, metrics

models, metrics = train_models(df)

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### ⚙️ Controls")

    product = st.selectbox("Select Product", ["Rice", "Milk", "Sugar"])

    st.markdown("---")
    st.markdown("### 🔮 Predict Demand")
    day_input = st.number_input("Enter Day Number", min_value=1, max_value=60, value=15)

    st.markdown("---")
    st.markdown("### 📐 Model Info")
    m = metrics[product]
    st.markdown(f"""
    | Metric | Value |
    |--------|-------|
    | R² Score | `{m['r2']}` |
    | MAE | `{m['mae']}` |
    | Slope | `{m['slope']}` |
    | Intercept | `{m['intercept']}` |
    """)

# ══════════════════════════════════════════════════════════════════════════════
# MAIN PAGE
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="big-title">🛒 Grocery Demand Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Linear Regression · Built-in Dataset · Real-time Forecast</div>', unsafe_allow_html=True)

# ── Prediction ─────────────────────────────────────────────────────────────
model      = models[product]
prediction = float(model.predict([[day_input]])[0])
prediction = max(0, round(prediction, 1))

# Alert logic
if prediction < 15:
    alert_html = f'<span class="badge-low">⚠️ Low Demand — Only {prediction} units expected</span>'
elif prediction >= 35:
    alert_html = f'<span class="badge-high">🚀 High Demand — {prediction} units expected</span>'
else:
    alert_html = f'<span class="badge-normal">✅ Normal Demand — {prediction} units expected</span>'

# ── KPI Row ────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f'<div class="card"><div class="card-title">Product</div><div class="card-value" style="font-size:1.5rem;">{product}</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="card"><div class="card-title">Day</div><div class="card-value">{day_input}</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="card"><div class="card-title">Predicted Demand</div><div class="card-value">{prediction}</div></div>', unsafe_allow_html=True)
with c4:
    r2_pct = round(metrics[product]["r2"] * 100, 1)
    st.markdown(f'<div class="card"><div class="card-title">Model Accuracy (R²)</div><div class="card-value">{r2_pct}%</div></div>', unsafe_allow_html=True)

st.markdown(alert_html, unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs(["📈 Forecast Chart", "📋 Dataset", "📊 All Products", "🧪 Model Evaluation"])

# ── TAB 1: Forecast Chart ──────────────────────────────────────────────────
with tab1:
    product_df  = df[df["product"] == product]
    future_days = np.arange(1, 61).reshape(-1, 1)
    trend_vals  = model.predict(future_days)

    fig = go.Figure()

    # Confidence band
    fig.add_trace(go.Scatter(
        x=list(range(1, 61)) + list(range(60, 0, -1)),
        y=list(trend_vals + 5) + list(reversed(list(trend_vals - 5))),
        fill='toself', fillcolor='rgba(255,107,53,0.08)',
        line=dict(color='rgba(0,0,0,0)'), showlegend=False, hoverinfo='skip'
    ))
    # Trend line
    fig.add_trace(go.Scatter(
        x=list(range(1, 61)), y=trend_vals,
        mode='lines', name='Trend (Regression)',
        line=dict(color='#ff6b35', width=2, dash='dot')
    ))
    # Actual data
    fig.add_trace(go.Scatter(
        x=product_df["day"], y=product_df["quantity_sold"],
        mode='lines+markers', name='Actual Sales',
        line=dict(color='#f7c59f', width=2.5),
        marker=dict(size=8, color='#ff6b35', line=dict(width=2, color='#1e1e2e'))
    ))
    # Prediction point
    fig.add_trace(go.Scatter(
        x=[day_input], y=[prediction],
        mode='markers', name=f'Day {day_input} Forecast',
        marker=dict(size=16, color='#6bffb0', symbol='diamond',
                    line=dict(width=2, color='#1e1e2e'))
    ))
    fig.add_vline(x=day_input, line_width=1, line_dash="dash",
                  line_color="rgba(107,255,176,0.35)")

    fig.update_layout(
        plot_bgcolor='#1e1e2e', paper_bgcolor='#1e1e2e',
        font=dict(family='Nunito', color='#aaa', size=12),
        xaxis=dict(title='Day', gridcolor='#2e2e42', color='#666'),
        yaxis=dict(title='Quantity Sold', gridcolor='#2e2e42', color='#666'),
        legend=dict(bgcolor='rgba(30,30,46,0.9)', bordercolor='#2e2e42', borderwidth=1),
        height=400, margin=dict(l=0, r=0, t=30, b=0),
        title=dict(text=f"{product} — Sales Forecast", font=dict(color='#eee', size=16))
    )
    st.plotly_chart(fig, use_container_width=True)

# ── TAB 2: Dataset ─────────────────────────────────────────────────────────
with tab2:
    st.subheader("Sales Data")
    filter_opt = st.radio("Show", ["All Products", product], horizontal=True)
    display_df = df if filter_opt == "All Products" else df[df["product"] == product]
    st.dataframe(display_df.reset_index(drop=True), use_container_width=True, height=400)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows",        len(display_df))
    col2.metric("Avg Qty",     f"{display_df['quantity_sold'].mean():.1f}")
    col3.metric("Max Qty",     int(display_df['quantity_sold'].max()))
    col4.metric("Min Qty",     int(display_df['quantity_sold'].min()))

# ── TAB 3: All Products ────────────────────────────────────────────────────
with tab3:
    colors = {"Rice": "#ff6b35", "Milk": "#52a9ff", "Sugar": "#c96bff"}
    fig2 = go.Figure()
    for p in df["product"].unique():
        pdata = df[df["product"] == p]
        fig2.add_trace(go.Scatter(
            x=pdata["day"], y=pdata["quantity_sold"],
            mode='lines+markers', name=p,
            line=dict(color=colors[p], width=2.5),
            marker=dict(size=6, color=colors[p], line=dict(width=1.5, color='#1e1e2e'))
        ))
    fig2.update_layout(
        plot_bgcolor='#1e1e2e', paper_bgcolor='#1e1e2e',
        font=dict(family='Nunito', color='#aaa'),
        xaxis=dict(title='Day', gridcolor='#2e2e42', color='#666'),
        yaxis=dict(title='Quantity Sold', gridcolor='#2e2e42', color='#666'),
        legend=dict(bgcolor='rgba(30,30,46,0.9)', bordercolor='#2e2e42', borderwidth=1),
        height=380, margin=dict(l=0, r=0, t=30, b=0),
        title=dict(text="All Products — Sales Comparison", font=dict(color='#eee', size=16))
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Summary table
    summary = df.groupby("product")["quantity_sold"].agg(
        Mean="mean", Min="min", Max="max", Total="sum"
    ).round(1).reset_index()
    st.dataframe(summary, use_container_width=True, hide_index=True)

# ── TAB 4: Model Evaluation ────────────────────────────────────────────────
with tab4:
    st.subheader("Actual vs Predicted — All Products")

    eval_df = df.copy()
    eval_df["predicted"] = eval_df.apply(
        lambda row: round(models[row["product"]].predict([[row["day"]]])[0], 1), axis=1
    )
    eval_df["error"] = (eval_df["quantity_sold"] - eval_df["predicted"]).round(2)

    fig3 = px.scatter(
        eval_df, x="quantity_sold", y="predicted", color="product",
        color_discrete_map=colors,
        labels={"quantity_sold": "Actual", "predicted": "Predicted"},
        title="Actual vs Predicted Demand"
    )
    # Perfect prediction line
    mn = eval_df["quantity_sold"].min()
    mx = eval_df["quantity_sold"].max()
    fig3.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode='lines',
                               name='Perfect Fit',
                               line=dict(color='#666', dash='dash', width=1.5)))
    fig3.update_layout(
        plot_bgcolor='#1e1e2e', paper_bgcolor='#1e1e2e',
        font=dict(family='Nunito', color='#aaa'),
        xaxis=dict(gridcolor='#2e2e42', color='#666'),
        yaxis=dict(gridcolor='#2e2e42', color='#666'),
        height=380, margin=dict(l=0, r=0, t=40, b=0),
        title=dict(font=dict(color='#eee', size=16))
    )
    st.plotly_chart(fig3, use_container_width=True)

    st.dataframe(eval_df, use_container_width=True, height=300)
