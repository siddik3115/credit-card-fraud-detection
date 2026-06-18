"""
Exploratory Data Analysis (EDA)
- Class distribution, Amount distribution
- Correlation heatmap
- Feature distributions (fraud vs normal)
Returns matplotlib figures for use in Streamlit
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ── colour palette ──────────────────────────────────────────────
NORMAL_COLOR = "#3B82F6"   # blue
FRAUD_COLOR  = "#EF4444"   # red


def class_distribution(df: pd.DataFrame) -> go.Figure:
    """Pie + bar showing fraud vs normal split."""
    counts = df['Class'].value_counts()
    labels = ['Normal', 'Fraud']
    values = [counts[0], counts[1]]

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "pie"}, {"type": "bar"}]],
        subplot_titles=("Class Share", "Transaction Count")
    )
    fig.add_trace(
        go.Pie(labels=labels, values=values,
               marker_colors=[NORMAL_COLOR, FRAUD_COLOR],
               hole=0.4, textinfo='label+percent'),
        row=1, col=1
    )
    fig.add_trace(
        go.Bar(x=labels, y=values,
               marker_color=[NORMAL_COLOR, FRAUD_COLOR],
               text=values, textposition='outside'),
        row=1, col=2
    )
    fig.update_layout(title="Class Distribution", showlegend=False,
                      height=380, template="plotly_white")
    return fig


def amount_distribution(df: pd.DataFrame) -> go.Figure:
    """Box plot + histogram of transaction amounts by class."""
    normal = df[df['Class'] == 0]['Amount']
    fraud  = df[df['Class'] == 1]['Amount']

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Amount Distribution (log scale)", "Box Plot")
    )
    fig.add_trace(go.Histogram(x=np.log1p(normal), name='Normal',
                               marker_color=NORMAL_COLOR, opacity=0.7,
                               nbinsx=60), row=1, col=1)
    fig.add_trace(go.Histogram(x=np.log1p(fraud), name='Fraud',
                               marker_color=FRAUD_COLOR, opacity=0.7,
                               nbinsx=60), row=1, col=1)
    fig.add_trace(go.Box(y=normal, name='Normal',
                         marker_color=NORMAL_COLOR), row=1, col=2)
    fig.add_trace(go.Box(y=fraud, name='Fraud',
                         marker_color=FRAUD_COLOR), row=1, col=2)
    fig.update_layout(title="Transaction Amount Analysis",
                      height=380, template="plotly_white", barmode='overlay')
    return fig


def correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Correlation matrix of all features."""
    corr = df.drop(columns=['Time'], errors='ignore').corr()
    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.columns.tolist(),
        colorscale='RdBu', zmid=0,
        text=np.round(corr.values, 2),
        hovertemplate='%{x} vs %{y}: %{z:.2f}<extra></extra>'
    ))
    fig.update_layout(title="Feature Correlation Heatmap",
                      height=600, template="plotly_white")
    return fig


def feature_violin(df: pd.DataFrame, features: list = None) -> go.Figure:
    """Violin plots for top PCA features split by class."""
    if features is None:
        # Pick V-features most correlated with Class
        v_cols = [c for c in df.columns if c.startswith('V')]
        corr = df[v_cols + ['Class']].corr()['Class'].drop('Class').abs()
        features = corr.nlargest(6).index.tolist()

    fig = make_subplots(rows=2, cols=3,
                        subplot_titles=features)
    positions = [(r+1, c+1) for r in range(2) for c in range(3)]

    for feat, (row, col) in zip(features, positions):
        for cls, color, name in [(0, NORMAL_COLOR, 'Normal'),
                                  (1, FRAUD_COLOR,  'Fraud')]:
            fig.add_trace(
                go.Violin(y=df[df['Class'] == cls][feat],
                          name=name, box_visible=True,
                          meanline_visible=True,
                          marker_color=color,
                          showlegend=(row == 1 and col == 1)),
                row=row, col=col
            )
    fig.update_layout(title="Top Feature Distributions by Class",
                      height=520, template="plotly_white",
                      violinmode='overlay')
    return fig


def summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Key summary statistics table."""
    total = len(df)
    fraud = df['Class'].sum()
    stats = {
        "Total Transactions": f"{total:,}",
        "Fraud Cases": f"{fraud:,}",
        "Normal Cases": f"{total - fraud:,}",
        "Fraud Rate (%)": f"{fraud/total*100:.4f}%",
        "Avg Fraud Amount": f"${df[df['Class']==1]['Amount'].mean():.2f}",
        "Avg Normal Amount": f"${df[df['Class']==0]['Amount'].mean():.2f}",
        "Max Transaction": f"${df['Amount'].max():,.2f}",
        "Missing Values": str(df.isnull().sum().sum()),
    }
    return pd.DataFrame(list(stats.items()), columns=["Metric", "Value"])
