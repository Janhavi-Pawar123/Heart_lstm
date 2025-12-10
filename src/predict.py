# src/predict.py
import joblib
import numpy as np
from tensorflow.keras.models import load_model

def load_artifacts(model_path='outputs/final_model.keras', imputer_path='outputs/imputer.joblib', scaler_path='outputs/scaler.joblib'):
    model = load_model(model_path)
    imputer = joblib.load(imputer_path)
    scaler = joblib.load(scaler_path)
    return model, imputer, scaler

def preprocess_input(sample_df, imputer, scaler, seq_len=None):
    X = imputer.transform(sample_df.values)
    Xs = scaler.transform(X)
    if seq_len is None:
        seq_len = Xs.shape[1]
    Xseq = Xs.reshape((Xs.shape[0], seq_len, 1))
    return Xseq

def predict(sample_df):
    model, imputer, scaler = load_artifacts()
    Xseq = preprocess_input(sample_df, imputer, scaler)
    probs = model.predict(Xseq).ravel()
    return probs
