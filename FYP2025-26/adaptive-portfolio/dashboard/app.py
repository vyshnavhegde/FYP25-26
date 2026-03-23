"""
Streamlit Dashboard — Adaptive Portfolio Management System

Run with:
  streamlit run dashboard/app.py
"""

import os, sys
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import TICKERS, INITIAL_CASH, MODEL_DIR
from backtesting.backtest import run_backtest
from utils.metrics import compute_metrics

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Adaptive Portfolio — DRL System",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Adaptive Portfolio Management System")
st.caption("Deep Reinforcement Learning · PPO + Transformer + GAN")

# ── Sidebar inputs ────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    start_date    = st.date_input("Start Date", value=pd.Timestamp("2023-01-01"))
    end_date      = st.date_input("End Date",   value=pd.Timestamp("2026-02-28"))
    initial_invest= st.number_input("Initial Investment ($)", min_value=1000, value=10000, step=1000)
    model_mode    = st.selectbox("Model", ["real (PPO + Transformer)", "gan (PPO + Transformer + GAN)"])
    mode_key      = "real" if model_mode.startswith("real") else "gan"
    run_btn       = st.button("▶ Run Backtest", type="primary", use_container_width=True)

    st.divider()
    st.markdown("**Assets**")
    for t in TICKERS:
        st.markdown(f"- {t}")

# ── Check model exists ────────────────────────────────────────────────────────
model_path = os.path.join(MODEL_DIR, f"ppo_{mode_key}.pt")
if not os.path.exists(model_path):
    st.warning(
        f"No trained model found at `{model_path}`. "
        "Please train first:\n\n"
        f"```bash\npython training/train_ppo.py --mode {mode_key}\n```"
    )
    st.stop()

# ── Run backtest ──────────────────────────────────────────────────────────────
if run_btn:
    with st.spinner("Running backtest..."):
        try:
            results = run_backtest(
                start_date=str(start_date),
                end_date=str(end_date),
                initial_cash=float(initial_invest),
                mode=mode_key,
            )
            st.session_state["results"] = results
        except Exception as e:
            st.error(f"Backtest failed: {e}")
            st.stop()

if "results" not in st.session_state:
    st.info("Configure parameters in the sidebar and click **Run Backtest**.")
    st.stop()

results = st.session_state["results"]
dates   = pd.to_datetime(results["dates"])
ppo_v   = results["ppo_values"]
eq_v    = results["equal_values"]
bah_v   = results["bah_values"]
w_hist  = results["weights_history"]
m_ppo   = results["metrics_ppo"]
m_eq    = results["metrics_equal"]
m_bah   = results["metrics_bah"]

# ── KPI cards ─────────────────────────────────────────────────────────────────
st.subheader("Performance Summary")
cols = st.columns(4)
kpis = [
    ("Cumulative Return", m_ppo["cum_return"], m_eq["cum_return"], "{:.1%}"),
    ("Sharpe Ratio",      m_ppo["sharpe"],     m_eq["sharpe"],     "{:.3f}"),
    ("Sortino Ratio",     m_ppo["sortino"],    m_eq["sortino"],    "{:.3f}"),
    ("Max Drawdown",     -m_ppo["max_drawdown"],-m_eq["max_drawdown"], "{:.1%}"),
]
for col, (label, ppo_val, eq_val, fmt) in zip(cols, kpis):
    delta = ppo_val - eq_val
    col.metric(label, fmt.format(ppo_val), f"{fmt.format(delta)} vs EqWt")

# ── Equity curve ──────────────────────────────────────────────────────────────
st.subheader("Equity Curve")
fig_eq = go.Figure()
T = min(len(dates), len(ppo_v) - 1)
fig_eq.add_trace(go.Scatter(x=dates[:T], y=ppo_v[1:T+1], name="PPO Agent",        line=dict(color="#00b4d8", width=2)))
fig_eq.add_trace(go.Scatter(x=dates[:T], y=eq_v[1:T+1],  name="Equal Weight",     line=dict(color="#90e0ef", width=1.5, dash="dash")))
fig_eq.add_trace(go.Scatter(x=dates[:T], y=bah_v[1:T+1], name="Buy & Hold",       line=dict(color="#caf0f8", width=1.5, dash="dot")))
fig_eq.update_layout(
    xaxis_title="Date", yaxis_title="Portfolio Value ($)",
    legend=dict(orientation="h", y=1.02), template="plotly_dark", height=400,
)
st.plotly_chart(fig_eq, use_container_width=True)

# ── Drawdown chart ────────────────────────────────────────────────────────────
def drawdown_series(values):
    peak = np.maximum.accumulate(values)
    return (values - peak) / (peak + 1e-9)

st.subheader("Drawdown")
fig_dd = go.Figure()
fig_dd.add_trace(go.Scatter(x=dates[:T], y=drawdown_series(ppo_v[1:T+1]), name="PPO Agent",    fill="tozeroy", line=dict(color="#ef233c")))
fig_dd.add_trace(go.Scatter(x=dates[:T], y=drawdown_series(eq_v[1:T+1]),  name="Equal Weight", line=dict(color="#8d99ae", dash="dash")))
fig_dd.update_layout(yaxis_tickformat=".0%", template="plotly_dark", height=300)
st.plotly_chart(fig_dd, use_container_width=True)

# ── Portfolio allocation over time ────────────────────────────────────────────
st.subheader("Portfolio Allocation Over Time")
if len(w_hist) > 0:
    w_df = pd.DataFrame(w_hist[:T], columns=TICKERS, index=dates[:len(w_hist[:T])])
    fig_alloc = go.Figure()
    colors = px.colors.qualitative.Plotly
    for i, ticker in enumerate(TICKERS):
        fig_alloc.add_trace(go.Scatter(
            x=w_df.index, y=w_df[ticker],
            name=ticker, stackgroup="one",
            line=dict(color=colors[i % len(colors)]),
        ))
    fig_alloc.update_layout(
        yaxis_tickformat=".0%", yaxis_title="Allocation",
        template="plotly_dark", height=350,
    )
    st.plotly_chart(fig_alloc, use_container_width=True)

    # Final allocation pie
    st.subheader("Suggested Allocation (Latest)")
    last_w = w_hist[-1]
    pie_df = pd.DataFrame({"Asset": TICKERS, "Weight": last_w})
    fig_pie = px.pie(pie_df, names="Asset", values="Weight", template="plotly_dark",
                     color_discrete_sequence=px.colors.qualitative.Plotly)
    col1, col2 = st.columns([1, 1])
    col1.plotly_chart(fig_pie, use_container_width=True)
    col2.dataframe(
        pie_df.assign(Weight=pie_df["Weight"].map("{:.1%}".format)).set_index("Asset"),
        use_container_width=True,
    )

# ── Comparison table ──────────────────────────────────────────────────────────
st.subheader("Strategy Comparison")
comp = pd.DataFrame({
    "Strategy"       : ["PPO Agent", "Equal Weight", "Buy & Hold"],
    "Cum. Return"    : [m_ppo["cum_return"], m_eq["cum_return"], m_bah["cum_return"]],
    "Sharpe"         : [m_ppo["sharpe"],     m_eq["sharpe"],     m_bah["sharpe"]],
    "Sortino"        : [m_ppo["sortino"],    m_eq["sortino"],    m_bah["sortino"]],
    "Max Drawdown"   : [m_ppo["max_drawdown"],m_eq["max_drawdown"],m_bah["max_drawdown"]],
}).set_index("Strategy")

st.dataframe(
    comp.style
        .format({"Cum. Return": "{:.2%}", "Sharpe": "{:.3f}", "Sortino": "{:.3f}", "Max Drawdown": "{:.2%}"})
        .highlight_max(subset=["Cum. Return","Sharpe","Sortino"], color="#1a472a")
        .highlight_min(subset=["Max Drawdown"], color="#1a472a"),
    use_container_width=True,
)

# ── Methodology expander ──────────────────────────────────────────────────────
with st.expander("📚 Methodology"):
    st.markdown("""
**PPO (Proximal Policy Optimization)**
PPO is an on-policy actor-critic RL algorithm. It optimises a clipped surrogate objective
to prevent destructively large policy updates, making training stable without a replay buffer.
The agent learns to allocate capital by maximising risk-adjusted returns (Sortino ratio) while
penalising drawdowns and excessive turnover.

**Transformer Encoder**
A multi-head self-attention Transformer processes the last `N` days of multi-asset features.
It captures long-range temporal dependencies and cross-asset correlations that simple MLPs miss.
The output embedding feeds directly into the PPO actor and critic heads.

**TimeGAN (Synthetic Data)**
A GAN with GRU-based generator and discriminator trained on real return sequences.
It generates synthetic market episodes — including rare regimes like crashes and rallies —
that augment the PPO training set. This improves generalisation to unseen market conditions
and reduces overfitting to the specific historical path.
    """)
