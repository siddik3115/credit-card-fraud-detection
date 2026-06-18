"""
Data Loader & Preprocessor
- Loads the Kaggle credit card fraud CSV
- Performs scaling and train/test split
- Handles class imbalance via SMOTE
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import os


def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV and do basic validation."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at: {filepath}")
    
    df = pd.read_csv(filepath)
    
    # Validate expected columns
    required_cols = {'Amount', 'Class'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Dataset must contain columns: {required_cols}")
    
    print(f"✅ Loaded dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"   Fraud cases : {df['Class'].sum():,} ({df['Class'].mean()*100:.2f}%)")
    print(f"   Normal cases: {(df['Class']==0).sum():,}")
    return df


def preprocess(df: pd.DataFrame, apply_smote: bool = True, random_state: int = 42):
    """
    Scale Amount, drop Time, split into train/test, optionally apply SMOTE.
    Returns: X_train, X_test, y_train, y_test, scaler, feature_names
    """
    df = df.copy()

    # Scale 'Amount'; drop 'Time' (not useful as raw timestamp)
    scaler = StandardScaler()
    df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
    drop_cols = ['Time', 'Amount']
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    X = df.drop(columns=['Class'])
    y = df['Class']
    feature_names = X.columns.tolist()

    # Stratified split to preserve fraud ratio
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    if apply_smote:
        sm = SMOTE(random_state=random_state)
        X_train, y_train = sm.fit_resample(X_train, y_train)
        print(f"✅ SMOTE applied → Training set: {y_train.value_counts().to_dict()}")

    return X_train, X_test, y_train, y_test, scaler, feature_names
