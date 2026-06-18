"""
Model Training & Evaluation
- Logistic Regression, Random Forest, XGBoost
- Isolation Forest (anomaly detection)
- Metrics: precision, recall, F1, ROC-AUC
- SHAP explainability
- Saves/loads models with joblib
"""

import numpy as np
import pandas as pd
import joblib, os, warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score, f1_score
)
from xgboost import XGBClassifier
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import shap

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODEL_DIR, exist_ok=True)


# ── Model definitions ───────────────────────────────────────────
def get_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight='balanced', random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, class_weight='balanced',
            n_jobs=-1, random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100, scale_pos_weight=100,
            use_label_encoder=False, eval_metric='logloss',
            random_state=42, verbosity=0
        ),
    }


# ── Training ────────────────────────────────────────────────────
def train_all(X_train, y_train, progress_cb=None) -> dict:
    """Train all classifiers and return fitted model dict."""
    models = get_models()
    trained = {}
    for i, (name, model) in enumerate(models.items()):
        if progress_cb:
            progress_cb(i / len(models), f"Training {name}…")
        model.fit(X_train, y_train)
        trained[name] = model
        joblib.dump(model, os.path.join(MODEL_DIR, f"{name.replace(' ','_')}.pkl"))
    if progress_cb:
        progress_cb(1.0, "All models trained ✅")
    return trained


def load_trained_models() -> dict:
    """Load previously saved models from disk."""
    models = {}
    for name in get_models():
        path = os.path.join(MODEL_DIR, f"{name.replace(' ','_')}.pkl")
        if os.path.exists(path):
            models[name] = joblib.load(path)
    return models


def models_exist() -> bool:
    return all(
        os.path.exists(os.path.join(MODEL_DIR, f"{n.replace(' ','_')}.pkl"))
        for n in get_models()
    )


# ── Evaluation ──────────────────────────────────────────────────
def evaluate_model(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    report = classification_report(y_test, y_pred, output_dict=True)
    return {
        "y_pred": y_pred,
        "y_prob": y_prob,
        "roc_auc": roc_auc_score(y_test, y_prob),
        "avg_precision": average_precision_score(y_test, y_prob),
        "f1": f1_score(y_test, y_pred),
        "confusion": confusion_matrix(y_test, y_pred),
        "report": report,
    }


def evaluate_all(trained_models: dict, X_test, y_test) -> dict:
    return {name: evaluate_model(m, X_test, y_test)
            for name, m in trained_models.items()}


# ── Plots ───────────────────────────────────────────────────────
def roc_curves_plot(results: dict, y_test) -> go.Figure:
    fig = go.Figure()
    colors = ["#3B82F6", "#10B981", "#F59E0B"]
    for (name, res), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr, mode='lines', name=f"{name} (AUC={res['roc_auc']:.3f})",
            line=dict(color=color, width=2)
        ))
    fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines',
                             line=dict(dash='dash', color='gray'),
                             name='Random', showlegend=True))
    fig.update_layout(title="ROC Curves", xaxis_title="False Positive Rate",
                      yaxis_title="True Positive Rate",
                      height=420, template="plotly_white")
    return fig


def precision_recall_plot(results: dict, y_test) -> go.Figure:
    fig = go.Figure()
    colors = ["#3B82F6", "#10B981", "#F59E0B"]
    for (name, res), color in zip(results.items(), colors):
        prec, rec, _ = precision_recall_curve(y_test, res['y_prob'])
        fig.add_trace(go.Scatter(
            x=rec, y=prec, mode='lines',
            name=f"{name} (AP={res['avg_precision']:.3f})",
            line=dict(color=color, width=2)
        ))
    fig.update_layout(title="Precision-Recall Curves",
                      xaxis_title="Recall", yaxis_title="Precision",
                      height=420, template="plotly_white")
    return fig


def confusion_matrix_plot(name: str, result: dict) -> go.Figure:
    cm = result['confusion']
    labels = ['Normal', 'Fraud']
    annotations = []
    for i in range(2):
        for j in range(2):
            annotations.append(dict(
                x=labels[j], y=labels[i],
                text=str(cm[i, j]), showarrow=False,
                font=dict(size=18, color='white')
            ))
    fig = go.Figure(go.Heatmap(
        z=cm, x=labels, y=labels,
        colorscale=[[0, '#1E3A5F'], [1, '#EF4444']],
        showscale=False
    ))
    fig.update_layout(
        title=f"Confusion Matrix — {name}",
        xaxis_title="Predicted", yaxis_title="Actual",
        annotations=annotations, height=360,
        template="plotly_white"
    )
    return fig


def metrics_comparison_table(results: dict) -> pd.DataFrame:
    rows = []
    for name, res in results.items():
        r = res['report']
        rows.append({
            "Model": name,
            "Precision (Fraud)": f"{r['1']['precision']:.4f}",
            "Recall (Fraud)":    f"{r['1']['recall']:.4f}",
            "F1 (Fraud)":        f"{res['f1']:.4f}",
            "ROC-AUC":           f"{res['roc_auc']:.4f}",
            "Avg Precision":     f"{res['avg_precision']:.4f}",
        })
    return pd.DataFrame(rows)


# ── SHAP ────────────────────────────────────────────────────────
def shap_analysis(model, X_test, model_name: str, max_samples: int = 200):
    """
    Returns SHAP values and a summary bar chart figure.
    Uses TreeExplainer for tree models, LinearExplainer for LR.
    """
    X_sample = X_test.iloc[:max_samples]

    if model_name == "Logistic Regression":
        explainer = shap.LinearExplainer(model, X_sample)
    else:
        explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(X_sample)

    # For binary tree models shap_values may be a list; take fraud class
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values

    mean_abs = np.abs(sv).mean(axis=0)
    feature_names = X_test.columns.tolist()
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Mean |SHAP|': mean_abs
    }).sort_values('Mean |SHAP|', ascending=True).tail(15)

    fig = go.Figure(go.Bar(
        x=importance_df['Mean |SHAP|'],
        y=importance_df['Feature'],
        orientation='h',
        marker_color='#7C3AED'
    ))
    fig.update_layout(
        title=f"SHAP Feature Importance — {model_name}",
        xaxis_title="Mean |SHAP value|",
        height=480, template="plotly_white"
    )
    return fig, importance_df


# ── Isolation Forest ────────────────────────────────────────────
def run_isolation_forest(X_train, X_test, y_test, contamination=0.002):
    """Unsupervised anomaly detection as a comparison."""
    iso = IsolationForest(contamination=contamination,
                         random_state=42, n_jobs=-1)
    iso.fit(X_train)
    preds = iso.predict(X_test)
    # IsolationForest: -1 = anomaly (fraud), 1 = normal
    y_pred = np.where(preds == -1, 1, 0)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    return {
        "model": iso,
        "y_pred": y_pred,
        "confusion": cm,
        "report": report,
        "f1": f1_score(y_test, y_pred),
    }


# ── Real-time scoring ───────────────────────────────────────────
def predict_single(model, scaler, feature_names: list, amount: float,
                   v_features: dict) -> dict:
    """Score a single transaction. Returns probability and label."""
    row = {f: 0.0 for f in feature_names}
    row['Amount_scaled'] = scaler.transform([[amount]])[0][0]
    for k, v in v_features.items():
        if k in row:
            row[k] = v
    X = pd.DataFrame([row])[feature_names]
    prob = model.predict_proba(X)[0][1]
    label = "🚨 FRAUD" if prob >= 0.5 else "✅ NORMAL"
    return {"probability": prob, "label": label}
