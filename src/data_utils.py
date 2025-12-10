# src/data_utils.py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import joblib

RANDOM_STATE = 42

def load_uc_heart(path='data/heart.csv'):
    # expects a CSV with label column 'target' (0/1)
    df = pd.read_csv(path)
    return df

def preprocess(df, label_col='target'):
    # simple imputation + scaling
    X = df.drop(columns=[label_col])
    y = df[label_col].values
    imputer = SimpleImputer(strategy='median')
    scaler = StandardScaler()
    X_imp = imputer.fit_transform(X)
    X_s = scaler.fit_transform(X_imp)
    return X_s, y, imputer, scaler

def create_sequences_from_features(X, seq_len=None):
    """
    Fallback: treat feature vector as sequence.
    X: (n_samples, n_features) -> output (n_samples, seq_len, 1)
    if seq_len is None -> seq_len = n_features
    """
    if seq_len is None:
        seq_len = X.shape[1]
    # If seq_len != n_features, we can pad/truncate features
    n_features = X.shape[1]
    if seq_len == n_features:
        return X.reshape((X.shape[0], seq_len, 1))
    elif seq_len < n_features:
        return X[:, :seq_len].reshape((X.shape[0], seq_len, 1))
    else:
        # pad with zeros
        pad = np.zeros((X.shape[0], seq_len - n_features))
        Xp = np.concatenate([X, pad], axis=1)
        return Xp.reshape((X.shape[0], seq_len, 1))

def train_test_split_sequences(X_seq, y, test_size=0.2, val_size=0.1):
    X_train, X_test, y_train, y_test = train_test_split(X_seq, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y)
    # split train to train+val
    val_rel = val_size / (1 - test_size)
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=val_rel, random_state=RANDOM_STATE, stratify=y_train)
    return X_tr, X_val, X_test, y_tr, y_val, y_test
