# src/model.py
import tensorflow as tf
from tensorflow.keras import layers, models

def build_lstm_model(seq_len, hidden_units=64, dropout=0.3):
    inp = layers.Input(shape=(seq_len, 1))
    x = layers.LSTM(hidden_units, return_sequences=True)(inp)
    x = layers.Dropout(dropout)(x)
    x = layers.LSTM(max(16, hidden_units//2))(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(32, activation='relu')(x)
    out = layers.Dense(1, activation='sigmoid')(x)
    model = models.Model(inputs=inp, outputs=out)
    model.compile(optimizer='adam', loss='binary_crossentropy',
                  metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
    return model
