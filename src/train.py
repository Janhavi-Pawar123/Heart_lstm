# src/train.py
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import os
import numpy as np
from src.data_utils import load_uc_heart, preprocess, create_sequences_from_features, train_test_split_sequences
from src.model import build_lstm_model
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

def main(data_path='data/heart.csv', out_dir='outputs', epochs=50, batch_size=32):
    os.makedirs(out_dir, exist_ok=True)
    df = load_uc_heart(data_path)
    X, y, imputer, scaler = preprocess(df)
    seq_len = X.shape[1]  # fallback: use n_features as seq length
    X_seq = create_sequences_from_features(X, seq_len=seq_len)
    X_tr, X_val, X_test, y_tr, y_val, y_test = train_test_split_sequences(X_seq, y)

    model = build_lstm_model(seq_len, hidden_units=64, dropout=0.3)
    model.summary()

    callbacks = [
        EarlyStopping(patience=6, restore_best_weights=True),
        ModelCheckpoint(os.path.join(out_dir, 'best_model.h5'), save_best_only=True)
    ]

    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks
    )

    # save scaler/imputer
    import joblib
    joblib.dump(imputer, os.path.join(out_dir, 'imputer.joblib'))
    joblib.dump(scaler, os.path.join(out_dir, 'scaler.joblib'))
    model.save(os.path.join(out_dir, 'final_model.keras'))

    # save history
    np.save(os.path.join(out_dir, 'history.npy'), history.history)

if __name__ == '__main__':
    main()
