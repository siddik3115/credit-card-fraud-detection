# 🛡️ Credit Card Fraud Detection System

End-to-end Machine Learning pipeline for detecting fraudulent transactions.
Built for internship project demonstration.

---

## 📁 Project Structure

```
fraud_detection/
├── app.py              ← Streamlit dashboard (main entry point)
├── data_loader.py      ← Data loading, scaling, SMOTE
├── eda.py              ← Exploratory Data Analysis charts
├── models_ml.py        ← Training, evaluation, SHAP, Isolation Forest
├── requirements.txt    ← Python dependencies
├── models/             ← Saved model files (auto-created after training)
└── README.md
```

---

## 🚀 Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Dataset
- Go to: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- Download `creditcard.csv` (144 MB)

### 3. Launch the dashboard
```bash
cd fraud_detection
streamlit run app.py
```

### 4. Use the App
1. Upload `creditcard.csv` via the sidebar
2. Toggle SMOTE on/off (recommended: ON)
3. Click **Train Models**
4. Explore all tabs

---

## 📊 ML Models Used

| Model               | Type          | Notes                            |
|---------------------|---------------|----------------------------------|
| Logistic Regression | Supervised    | Baseline, fast, interpretable    |
| Random Forest       | Supervised    | Ensemble, handles non-linearity  |
| XGBoost             | Supervised    | Best performance typically       |
| Isolation Forest    | Unsupervised  | Anomaly detection, no labels     |

---

## 📈 Evaluation Metrics

- **Recall** — most important (minimize missed fraud)
- **Precision** — avoid too many false alarms
- **F1-Score** — harmonic mean of precision & recall
- **ROC-AUC** — overall model discrimination
- **SHAP** — model explainability

---

## ⚙️ Key Techniques

- **SMOTE** — Synthetic Minority Oversampling to handle class imbalance (0.17% fraud)
- **StandardScaler** — Normalize transaction Amount
- **SHAP values** — Explain which features drive each prediction
- **Real-time scoring** — Score individual transactions via the dashboard

---

## 🎓 Internship Notes

The dataset has **284,807 transactions** with only **492 frauds (0.17%)** — a highly imbalanced problem.
SMOTE synthetically generates fraud samples during training to help models learn fraud patterns.
In production, you'd use real-time streaming (Kafka + model serving) instead of Streamlit.
