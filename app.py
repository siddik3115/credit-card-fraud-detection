"""
Credit Card Fraud Detection — Streamlit Dashboard
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import os, sys

sys.path.insert(0, os.path.dirname(__file__))
from data_loader import load_data, preprocess
import eda
import models_ml as ml

# ── Page config ─────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
  [data-testid="stSidebar"] { background: #0F172A; }
  [data-testid="stSidebar"] * { color: #E2E8F0 !important; }
  .metric-card {
    background: #1E293B; border-radius: 12px;
    padding: 1.2rem 1.5rem; text-align: center;
    border-left: 4px solid #3B82F6;
  }
  .fraud-badge {
    background: #FEE2E2; color: #DC2626;
    border-radius: 8px; padding: 0.3rem 0.8rem;
    font-weight: 700; font-size: 1.1rem;
  }
  .normal-badge {
    background: #DCFCE7; color: #16A34A;
    border-radius: 8px; padding: 0.3rem 0.8rem;
    font-weight: 700; font-size: 1.1rem;
  }
  div[data-testid="stTabs"] button { font-size: 0.95rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ Fraud Detector")
    st.markdown("---")
    uploaded = st.file_uploader(
        "Upload creditcard.csv",
        type=["csv"],
        help="Download from Kaggle: mlg-ulb/creditcardfraud"
    )
    st.markdown("---")
    apply_smote = st.toggle("Apply SMOTE", value=True,
                            help="Oversample minority class for training")
    train_btn   = st.button("🚀 Train Models", use_container_width=True,
                            type="primary")
    st.markdown("---")
    st.caption("Internship Project · Credit Card Fraud Detection")

# ── Session state ────────────────────────────────────────────────
for key in ['df', 'trained', 'results', 'X_test', 'y_test',
            'scaler', 'feature_names']:
    if key not in st.session_state:
        st.session_state[key] = None

# ── Load data on upload ──────────────────────────────────────────
if uploaded:
    try:
        df = pd.read_csv(uploaded)
        st.session_state.df = df
    except Exception as e:
        st.error(f"Error reading file: {e}")

# ── Train on button click ────────────────────────────────────────
if train_btn:
    if st.session_state.df is None:
        st.sidebar.error("⚠️ Please upload the dataset first.")
    else:
        with st.spinner("Preprocessing data…"):
            X_tr, X_te, y_tr, y_te, scaler, feat = preprocess(
                st.session_state.df, apply_smote=apply_smote
            )
            st.session_state.X_test       = X_te
            st.session_state.y_test       = y_te
            st.session_state.scaler       = scaler
            st.session_state.feature_names = feat

        prog = st.sidebar.progress(0)
        status = st.sidebar.empty()
        def cb(p, msg):
            prog.progress(p)
            status.text(msg)

        trained = ml.train_all(X_tr, y_tr, progress_cb=cb)
        results = ml.evaluate_all(trained, X_te, y_te)
        st.session_state.trained = trained
        st.session_state.results = results
        st.sidebar.success("✅ Training complete!")

# ── Main content ─────────────────────────────────────────────────
st.title("🛡️ Credit Card Fraud Detection System")
st.caption("End-to-end ML pipeline · EDA · Model Comparison · SHAP Explainability")
st.markdown("---")

if st.session_state.df is None:
    # Landing state
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**Step 1 — Upload**\nUpload `creditcard.csv` from the Kaggle dataset in the sidebar.")
    with col2:
        st.info("**Step 2 — Train**\nClick *Train Models* to run the full ML pipeline.")
    with col3:
        st.info("**Step 3 — Explore**\nNavigate tabs to explore EDA, model results, and real-time scoring.")
    st.stop()

df = st.session_state.df

# ── KPI strip ────────────────────────────────────────────────────
total  = len(df)
fraud  = int(df['Class'].sum())
normal = total - fraud
rate   = fraud / total * 100

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Transactions", f"{total:,}")
c2.metric("Fraud Cases",  f"{fraud:,}",  delta=f"{rate:.3f}%", delta_color="inverse")
c3.metric("Normal Cases", f"{normal:,}")
c4.metric("Dataset Columns", str(df.shape[1]))

st.markdown("---")

# ── Tabs ─────────────────────────────────────────────────────────
tabs = st.tabs([
    "📊 EDA",
    "🤖 Model Results",
    "🔍 SHAP Explainability",
    "🌲 Isolation Forest",
    "⚡ Real-time Scoring"
])

# ━━━━ TAB 1 : EDA ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tabs[0]:
    st.subheader("Exploratory Data Analysis")

    st.markdown("#### Summary Statistics")
    stats = eda.summary_stats(df)
    st.dataframe(stats, use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(eda.class_distribution(df), use_container_width=True)
    with col_b:
        st.plotly_chart(eda.amount_distribution(df), use_container_width=True)

    st.plotly_chart(eda.feature_violin(df), use_container_width=True)

    with st.expander("🔥 Correlation Heatmap (may be slow for large data)"):
        st.plotly_chart(eda.correlation_heatmap(df), use_container_width=True)

    with st.expander("📄 Raw Data Preview"):
        st.dataframe(df.head(100), use_container_width=True)

# ━━━━ TAB 2 : MODEL RESULTS ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tabs[1]:
    if st.session_state.results is None:
        st.info("Train the models first using the sidebar button.")
    else:
        results = st.session_state.results
        y_test  = st.session_state.y_test

        st.subheader("Model Comparison")
        cmp_df = ml.metrics_comparison_table(results)
        st.dataframe(cmp_df, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(ml.roc_curves_plot(results, y_test),
                            use_container_width=True)
        with c2:
            st.plotly_chart(ml.precision_recall_plot(results, y_test),
                            use_container_width=True)

        st.subheader("Confusion Matrices")
        cols = st.columns(len(results))
        for col, (name, res) in zip(cols, results.items()):
            with col:
                st.plotly_chart(ml.confusion_matrix_plot(name, res),
                                use_container_width=True)

# ━━━━ TAB 3 : SHAP ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tabs[2]:
    if st.session_state.trained is None:
        st.info("Train the models first using the sidebar button.")
    else:
        st.subheader("SHAP Feature Importance")
        model_choice = st.selectbox(
            "Select model for SHAP analysis",
            list(st.session_state.trained.keys())
        )
        with st.spinner("Computing SHAP values…"):
            fig_shap, shap_df = ml.shap_analysis(
                st.session_state.trained[model_choice],
                st.session_state.X_test,
                model_choice
            )
        st.plotly_chart(fig_shap, use_container_width=True)
        st.markdown("**Top Features Table**")
        st.dataframe(shap_df.sort_values('Mean |SHAP|', ascending=False)
                     .reset_index(drop=True),
                     use_container_width=True)

# ━━━━ TAB 4 : ISOLATION FOREST ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tabs[3]:
    if st.session_state.X_test is None:
        st.info("Train the models first using the sidebar button.")
    else:
        st.subheader("Isolation Forest — Anomaly Detection")
        st.markdown("""
        Isolation Forest is an **unsupervised** approach — it doesn't use labels during training.
        It isolates anomalies by randomly partitioning features, assuming fraudulent transactions
        are easier to isolate (shorter paths in the tree).
        """)
        with st.spinner("Running Isolation Forest…"):
            iso_res = ml.run_isolation_forest(
                st.session_state.X_test,
                st.session_state.X_test,
                st.session_state.y_test
            )

        r = iso_res['report']
        col1, col2, col3 = st.columns(3)
        col1.metric("Precision (Fraud)", f"{r['1']['precision']:.4f}")
        col2.metric("Recall (Fraud)",    f"{r['1']['recall']:.4f}")
        col3.metric("F1-Score",          f"{iso_res['f1']:.4f}")

        st.plotly_chart(
            ml.confusion_matrix_plot("Isolation Forest", iso_res),
            use_container_width=True
        )
        st.info("💡 Isolation Forest tends to have lower precision but is useful when labels are unavailable.")

# ━━━━ TAB 5 : REAL-TIME SCORING ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tabs[4]:
    st.subheader("⚡ Real-time Transaction Scoring")

    if st.session_state.trained is None:
        st.info("Train the models first using the sidebar button.")
    else:
        st.markdown("Enter transaction details below to get an instant fraud prediction.")

        scoring_model = st.selectbox(
            "Model to use", list(st.session_state.trained.keys()), key="score_model"
        )

        col_a, col_b = st.columns([1, 2])
        with col_a:
            amount = st.number_input("Transaction Amount ($)",
                                     min_value=0.01, max_value=50000.0,
                                     value=150.0, step=0.01)

        with col_b:
            st.markdown("**PCA Features (V1–V5)** — adjust to simulate suspicious patterns:")
            v_vals = {}
            vcols = st.columns(5)
            for i, vcol in enumerate(vcols, 1):
                with vcol:
                    v_vals[f'V{i}'] = st.number_input(
                        f"V{i}", value=0.0, step=0.1,
                        key=f"v{i}", format="%.2f"
                    )

        if st.button("🔍 Predict", type="primary", use_container_width=True):
            result = ml.predict_single(
                st.session_state.trained[scoring_model],
                st.session_state.scaler,
                st.session_state.feature_names,
                amount, v_vals
            )
            prob = result['probability']
            label = result['label']

            st.markdown("---")
            rc1, rc2, rc3 = st.columns(3)
            rc1.metric("Fraud Probability", f"{prob*100:.2f}%")
            rc2.metric("Decision", label)
            risk = "🔴 HIGH" if prob > 0.7 else ("🟡 MEDIUM" if prob > 0.3 else "🟢 LOW")
            rc3.metric("Risk Level", risk)

            # Probability gauge
            import plotly.graph_objects as go
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Fraud Probability (%)"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#EF4444" if prob > 0.5 else "#10B981"},
                    'steps': [
                        {'range': [0, 30],  'color': '#DCFCE7'},
                        {'range': [30, 70], 'color': '#FEF9C3'},
                        {'range': [70, 100],'color': '#FEE2E2'},
                    ],
                    'threshold': {'line': {'color': "red", 'width': 4},
                                  'thickness': 0.75, 'value': 50}
                }
            ))
            gauge.update_layout(height=280)
            st.plotly_chart(gauge, use_container_width=True)

        st.markdown("---")
        st.markdown("### 🎲 Test with Real Examples from Dataset")
        if st.button("Load Random Fraud Transaction"):
            fraud_row = df[df['Class'] == 1].sample(1).iloc[0]
            st.json({
                "Amount": float(fraud_row['Amount']),
                "V1": float(fraud_row.get('V1', 0)),
                "V2": float(fraud_row.get('V2', 0)),
                "V3": float(fraud_row.get('V3', 0)),
                "True Label": "FRAUD 🚨"
            })
