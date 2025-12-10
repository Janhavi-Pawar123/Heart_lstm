# src/eval.py
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import joblib

def evaluate(model_path='outputs/final_model.keras', data_path='data/heart.csv'):
    from src.data_utils import load_uc_heart, preprocess, create_sequences_from_features, train_test_split_sequences
    df = load_uc_heart(data_path)
    X, y, imputer, scaler = preprocess(df)
    seq_len = X.shape[1]
    X_seq = create_sequences_from_features(X, seq_len=seq_len)
    _, _, X_test, _, _, y_test = train_test_split_sequences(X_seq, y)

    model = load_model(model_path)
    y_prob = model.predict(X_test).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    print("Accuracy:", acc)
    print("Precision:", prec)
    print("Recall:", rec)
    print("F1:", f1)
    print("ROC AUC:", auc)
    print("Confusion matrix:\n", cm)

if __name__ == '__main__':
    evaluate()
