
'''import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# -------------------- Load Dataset --------------------
def load_data(path="data/heart.csv"):
    df = pd.read_csv(path)
    X = df.drop(columns=["target"])
    y = df["target"].values
    X = StandardScaler().fit_transform(X)
    return X, y

# -------------------- LSTM Model --------------------
def build_lstm(seq_len):
    model = models.Sequential([
        layers.Input(shape=(seq_len, 1)),
        layers.LSTM(128, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(1, activation='sigmoid')
    ])
    opt = optimizers.Adam(learning_rate=0.0003)
    model.compile(optimizer=opt, loss='binary_crossentropy', metrics=['accuracy'])
    return model

# -------------------- RNN Model --------------------
def build_rnn(seq_len):
    model = models.Sequential([
        layers.Input(shape=(seq_len, 1)),
        layers.SimpleRNN(64, return_sequences=False),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(1, activation='sigmoid')
    ])
    opt = optimizers.Adam(learning_rate=0.001)
    model.compile(optimizer=opt, loss='binary_crossentropy', metrics=['accuracy'])
    return model

# -------------------- Compare Models --------------------
def evaluate_models():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    results = {}

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    y_prob = lr.predict_proba(X_test)[:, 1]
    results["Logistic Regression"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_split=3,
        min_samples_leaf=2,
        random_state=42
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]
    results["Random Forest"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # LSTM
    seq_len = X_train.shape[1]
    X_train_lstm = X_train.reshape((X_train.shape[0], seq_len, 1))
    X_test_lstm = X_test.reshape((X_test.shape[0], seq_len, 1))

    lstm = build_lstm(seq_len)
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-5)
    ]
    lstm.fit(X_train_lstm, y_train, validation_split=0.1, epochs=80, batch_size=16, callbacks=callbacks, verbose=0)
    y_prob = lstm.predict(X_test_lstm).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    results["LSTM"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # RNN
    rnn = build_rnn(seq_len)
    rnn.fit(X_train_lstm, y_train, validation_split=0.1, epochs=60, batch_size=16, verbose=0)
    y_prob = rnn.predict(X_test_lstm).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    results["RNN"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }



    # ---------------- HYBRID MODELS ---------------- #

    # ---- LSTM + Random Forest ----
    lstm_hybrid = build_lstm(seq_len)
    lstm_hybrid.fit(X_train_lstm, y_train, epochs=40, batch_size=16, verbose=0)
    # Extract LSTM embeddings (last layer outputs)
    get_embeddings = tf.keras.Model(inputs=lstm_hybrid.input,
                                    outputs=lstm_hybrid.layers[-2].output)
    X_train_embed = get_embeddings.predict(X_train_lstm)
    X_test_embed = get_embeddings.predict(X_test_lstm)

    rf_hybrid = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_hybrid.fit(X_train_embed, y_train)
    y_pred = rf_hybrid.predict(X_test_embed)
    y_prob = rf_hybrid.predict_proba(X_test_embed)[:, 1]
    results["Hybrid (LSTM + RF)"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # ---- LSTM + Logistic Regression ----
    lstm_meta = build_lstm(seq_len)
    lstm_meta.fit(X_train_lstm, y_train, epochs=40, batch_size=16, verbose=0)
    get_embed2 = tf.keras.Model(inputs=lstm_meta.input,
                                outputs=lstm_meta.layers[-2].output)
    X_train_embed2 = get_embed2.predict(X_train_lstm)
    X_test_embed2 = get_embed2.predict(X_test_lstm)

    meta_lr = LogisticRegression(max_iter=1000)
    meta_lr.fit(X_train_embed2, y_train)
    y_pred = meta_lr.predict(X_test_embed2)
    y_prob = meta_lr.predict_proba(X_test_embed2)[:, 1]
    results["Hybrid (LSTM + LR)"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    return results





# -------------------- SHAP Feature Importance (fixed) --------------------
import shap

def compute_feature_importance():
    """Compute SHAP feature importances safely for heart dataset."""
    df = pd.read_csv("data/heart.csv")
    X = df.drop(columns=["target"])
    y = df["target"]

    # Train Random Forest
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        min_samples_split=3,
        min_samples_leaf=2,
        random_state=42
    )
    rf.fit(X, y)

    # Compute SHAP values
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X)

    # Safe handling of feature names and SHAP importances
    importances = np.abs(shap_values[1]).mean(axis=0)
    feature_names = list(X.columns)

    # Ensure equal lengths
    if len(importances) != len(feature_names):
        importances = importances[:len(feature_names)]

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values(by="importance", ascending=False)

    # Save to CSV
    importance_df.to_csv("data/feature_importance.csv", index=False)
    print("✅ Feature importance saved to data/feature_importance.csv")
    return importance_df


if __name__ == "__main__":
    res = evaluate_models()
    for name, m in res.items():
        print(f"{name}: acc={m['accuracy']:.3f}, f1={m['f1']:.3f}, auc={m['roc_auc']:.3f}")'''




# src/compare_models.py
'''import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# -------------------------------------------------------------------
# 🧩 Load Data
# -------------------------------------------------------------------
def load_data(path="data/heart.csv"):
    df = pd.read_csv(path)
    X = df.drop(columns=["target"])
    y = df["target"].values
    X = StandardScaler().fit_transform(X)
    return X, y

# -------------------------------------------------------------------
# 🧠 Build Models
# -------------------------------------------------------------------
def build_lstm(seq_len):
    model = models.Sequential([
        layers.Input(shape=(seq_len, 1)),
        layers.LSTM(128, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(1, activation='sigmoid')
    ])
    opt = optimizers.Adam(learning_rate=0.0003)
    model.compile(optimizer=opt, loss='binary_crossentropy', metrics=['accuracy'])
    return model


def build_rnn(seq_len):
    model = models.Sequential([
        layers.SimpleRNN(64, input_shape=(seq_len, 1), return_sequences=True),
        layers.Dropout(0.3),
        layers.SimpleRNN(32, return_sequences=False),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# -------------------------------------------------------------------
# ⚙️ Evaluate All Models
# -------------------------------------------------------------------
def evaluate_models():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    results = {}

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    y_prob = lr.predict_proba(X_test)[:, 1]
    results["Logistic Regression"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_split=4,
        min_samples_leaf=3,
        random_state=42
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]
    results["Random Forest"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # Reshape data for deep learning models
    seq_len = X_train.shape[1]
    X_train_seq = X_train.reshape((X_train.shape[0], seq_len, 1))
    X_test_seq = X_test.reshape((X_test.shape[0], seq_len, 1))

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-5)
    ]

    # LSTM
    lstm = build_lstm(seq_len)
    lstm.fit(X_train_seq, y_train, validation_split=0.1,
             epochs=50, batch_size=16, callbacks=callbacks, verbose=0)
    y_prob = lstm.predict(X_test_seq).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    results["LSTM"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # RNN
    rnn = build_rnn(seq_len)
    rnn.fit(X_train_seq, y_train, validation_split=0.1,
            epochs=50, batch_size=16, callbacks=callbacks, verbose=0)
    y_prob = rnn.predict(X_test_seq).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    results["RNN"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # -------------------------------------------------------------------
    # 🔀 HYBRID MODELS
    # -------------------------------------------------------------------

    # Hybrid 1: LSTM + Random Forest
    lstm_hybrid = build_lstm(seq_len)
    lstm_hybrid.fit(X_train_seq, y_train, epochs=40, batch_size=16, verbose=0)
    get_embeddings = tf.keras.Model(inputs=lstm_hybrid.input,
                                    outputs=lstm_hybrid.layers[-2].output)
    X_train_embed = get_embeddings.predict(X_train_seq)
    X_test_embed = get_embeddings.predict(X_test_seq)

    rf_hybrid = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_hybrid.fit(X_train_embed, y_train)
    y_pred = rf_hybrid.predict(X_test_embed)
    y_prob = rf_hybrid.predict_proba(X_test_embed)[:, 1]
    results["Hybrid (LSTM + RF)"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # Hybrid 2: LSTM + Logistic Regression
    lstm_meta = build_lstm(seq_len)
    lstm_meta.fit(X_train_seq, y_train, epochs=40, batch_size=16, verbose=0)
    get_embed2 = tf.keras.Model(inputs=lstm_meta.input,
                                outputs=lstm_meta.layers[-2].output)
    X_train_embed2 = get_embed2.predict(X_train_seq)
    X_test_embed2 = get_embed2.predict(X_test_seq)

    meta_lr = LogisticRegression(max_iter=1000)
    meta_lr.fit(X_train_embed2, y_train)
    y_pred = meta_lr.predict(X_test_embed2)
    y_prob = meta_lr.predict_proba(X_test_embed2)[:, 1]
    results["Hybrid (LSTM + LR)"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

import json
with open("data/compare_results.json", "w") as f:
    json.dump(results, f, indent=2)


# --- Hybrid Models ---
results["Hybrid (LSTM + RF)"] = {
    "accuracy": accuracy_score(y_test, y_pred_rf),
    "f1": f1_score(y_test, y_pred_rf),
    "roc_auc": roc_auc_score(y_test, y_prob_rf)
}

results["Hybrid (LSTM + LR)"] = {
    "accuracy": accuracy_score(y_test, y_pred_lr),
    "f1": f1_score(y_test, y_pred_lr),
    "roc_auc": roc_auc_score(y_test, y_prob_lr)
}





# -------------------------------------------------------------------
# 🔍 Feature-importance helper (for /explain route)
# -------------------------------------------------------------------
import shap

def compute_feature_importance():
    """Compute SHAP feature importances for Random Forest model."""
    df = pd.read_csv("data/heart.csv")
    X = df.drop(columns=["target"])
    y = df["target"]

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X, y)

    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X)

    importances = np.abs(shap_values[1]).mean(axis=0)
    feature_names = list(X.columns)
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values(by="importance", ascending=False)

    importance_df.to_csv("data/feature_importance.csv", index=False)
    print("✅ feature_importance.csv saved")
    return importance_df

    return results

# -------------------------------------------------------------------
# 🧪 Run for testing (optional)
# -------------------------------------------------------------------
if __name__ == "__main__":
    res = evaluate_models()
    for name, m in res.items():
        print(f"{name}: acc={m['accuracy']:.3f}, f1={m['f1']:.3f}, auc={m['roc_auc']:.3f}")'''




'''import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import shap, json

# ------------------------------------------------------------
# 🧩 Load Dataset
# ------------------------------------------------------------
def load_data(path="data/heart.csv"):
    df = pd.read_csv(path)
    X = df.drop(columns=["target"])
    y = df["target"].values
    X = StandardScaler().fit_transform(X)
    return X, y


# ------------------------------------------------------------
# 🧠 Model Builders
# ------------------------------------------------------------
def build_lstm(seq_len):
    model = models.Sequential([
        layers.Input(shape=(seq_len, 1)),
        layers.LSTM(128, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(1, activation='sigmoid')
    ])
    opt = optimizers.Adam(learning_rate=0.0003)
    model.compile(optimizer=opt, loss='binary_crossentropy', metrics=['accuracy'])
    return model


def build_rnn(seq_len):
    model = models.Sequential([
        layers.SimpleRNN(64, input_shape=(seq_len, 1), return_sequences=True),
        layers.Dropout(0.3),
        layers.SimpleRNN(32, return_sequences=False),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


# ------------------------------------------------------------
# ⚙️ Evaluate and Compare Models
# ------------------------------------------------------------
def evaluate_models():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    results = {}

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    y_prob = lr.predict_proba(X_test)[:, 1]
    results["Logistic Regression"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_split=4,
        min_samples_leaf=3,
        random_state=42
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]
    results["Random Forest"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # Deep Learning models
    seq_len = X_train.shape[1]
    X_train_seq = X_train.reshape((X_train.shape[0], seq_len, 1))
    X_test_seq = X_test.reshape((X_test.shape[0], seq_len, 1))

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-5)
    ]

    # LSTM
    lstm = build_lstm(seq_len)
    lstm.fit(X_train_seq, y_train, validation_split=0.1,
             epochs=20, batch_size=16, callbacks=callbacks, verbose=0)
    y_prob = lstm.predict(X_test_seq).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    results["LSTM"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # RNN
    rnn = build_rnn(seq_len)
    rnn.fit(X_train_seq, y_train, validation_split=0.1,
            epochs=20, batch_size=16, callbacks=callbacks, verbose=0)
    y_prob = rnn.predict(X_test_seq).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    results["RNN"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # ------------------------------------------------------------
    # 🔀 Hybrid Models
    # ------------------------------------------------------------

    # LSTM + Random Forest
    # --- Hybrid 1: LSTM + Random Forest ---
    lstm_hybrid = build_lstm(seq_len)
# make sure the model has a defined graph
    lstm_hybrid.build((None, seq_len, 1))
    lstm_hybrid.fit(X_train_seq, y_train, epochs=5, batch_size=16, verbose=0)

# now it is safe to create the embedding model
    get_embeddings = tf.keras.Model(
        inputs=lstm_hybrid.inputs,
        outputs=lstm_hybrid.layers[-2].output
)
    X_train_embed = get_embeddings.predict(X_train_seq)
    X_test_embed = get_embeddings.predict(X_test_seq)



    # LSTM + Logistic Regression
  # --- Hybrid 2: LSTM + Logistic Regression ---
    lstm_meta = build_lstm(seq_len)
    lstm_meta.build((None, seq_len, 1))
    lstm_meta.fit(X_train_seq, y_train, epochs=5, batch_size=16, verbose=0)

    get_embed2 = tf.keras.Model(
    inputs=lstm_meta.inputs,
    outputs=lstm_meta.layers[-2].output
)
    X_train_embed2 = get_embed2.predict(X_train_seq)
    X_test_embed2 = get_embed2.predict(X_test_seq)



    # Save for web loading
    with open("data/compare_results.json", "w") as f:
        json.dump(results, f, indent=2)

    return results


# ------------------------------------------------------------
# 🔍 Feature Importance for Explainability
# ------------------------------------------------------------
def compute_feature_importance():
    """Compute SHAP feature importances for Random Forest."""
    df = pd.read_csv("data/heart.csv")
    X = df.drop(columns=["target"])
    y = df["target"]

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X, y)

    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X)

    importances = np.abs(shap_values[1]).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance": importances
    }).sort_values(by="importance", ascending=False)

    importance_df.to_csv("data/feature_importance.csv", index=False)
    print("✅ feature_importance.csv saved")
    return importance_df


# ------------------------------------------------------------
# 🧪 Run Directly for Testing
# ------------------------------------------------------------
if __name__ == "__main__":
    res = evaluate_models()
    for name, m in res.items():
        print(f"{name}: acc={m['accuracy']:.3f}, f1={m['f1']:.3f}, auc={m['roc_auc']:.3f}")'''







import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import shap, json, os


# ------------------------------------------------------------
# 🧩 Load Dataset
# ------------------------------------------------------------
def load_data(path="data/heart.csv"):
    df = pd.read_csv(path)
    X = df.drop(columns=["target"])
    y = df["target"].values
    X = StandardScaler().fit_transform(X)
    return X, y


# ------------------------------------------------------------
# 🧠 Model Builders
# ------------------------------------------------------------
def build_lstm(seq_len):
    model = models.Sequential([
        layers.Input(shape=(seq_len, 1)),
        layers.LSTM(128, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(1, activation='sigmoid')
    ])
    opt = optimizers.Adam(learning_rate=0.0003)
    model.compile(optimizer=opt, loss='binary_crossentropy', metrics=['accuracy'])
    return model


def build_rnn(seq_len):
    model = models.Sequential([
        layers.SimpleRNN(64, input_shape=(seq_len, 1), return_sequences=True),
        layers.Dropout(0.3),
        layers.SimpleRNN(32, return_sequences=False),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


# ------------------------------------------------------------
# ⚙️ Evaluate and Compare Models
# ------------------------------------------------------------
def evaluate_models():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    results = {}

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    y_prob = lr.predict_proba(X_test)[:, 1]
    results["Logistic Regression"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_split=4,
        min_samples_leaf=3,
        random_state=42
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]
    results["Random Forest"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # Reshape data for LSTM/RNN
    seq_len = X_train.shape[1]
    X_train_seq = X_train.reshape((X_train.shape[0], seq_len, 1))
    X_test_seq = X_test.reshape((X_test.shape[0], seq_len, 1))

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-5)
    ]

    # LSTM
    lstm = build_lstm(seq_len)
    lstm.fit(X_train_seq, y_train, validation_split=0.1,
             epochs=10, batch_size=16, callbacks=callbacks, verbose=0)
    y_prob = lstm.predict(X_test_seq).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    results["LSTM"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # RNN
    rnn = build_rnn(seq_len)
    rnn.fit(X_train_seq, y_train, validation_split=0.1,
            epochs=10, batch_size=16, callbacks=callbacks, verbose=0)
    y_prob = rnn.predict(X_test_seq).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    results["RNN"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # ------------------------------------------------------------
    # 🔀 HYBRID MODELS
    # ------------------------------------------------------------

    # Hybrid 1: LSTM + Random Forest
    lstm_hybrid = build_lstm(seq_len)
    lstm_hybrid.build((None, seq_len, 1))   # make sure model has input
    lstm_hybrid.fit(X_train_seq, y_train, epochs=5, batch_size=16, verbose=0)

    embed_model = tf.keras.Model(
        inputs=lstm_hybrid.inputs,
        outputs=lstm_hybrid.layers[-2].output
    )
    X_train_embed = embed_model.predict(X_train_seq)
    X_test_embed = embed_model.predict(X_test_seq)

    rf_hybrid = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_hybrid.fit(X_train_embed, y_train)
    y_pred = rf_hybrid.predict(X_test_embed)
    y_prob = rf_hybrid.predict_proba(X_test_embed)[:, 1]
    results["Hybrid (LSTM + RF)"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # Hybrid 2: LSTM + Logistic Regression
    lstm_meta = build_lstm(seq_len)
    lstm_meta.build((None, seq_len, 1))
    lstm_meta.fit(X_train_seq, y_train, epochs=5, batch_size=16, verbose=0)

    embed_model2 = tf.keras.Model(
        inputs=lstm_meta.inputs,
        outputs=lstm_meta.layers[-2].output
    )
    X_train_embed2 = embed_model2.predict(X_train_seq)
    X_test_embed2 = embed_model2.predict(X_test_seq)

    meta_lr = LogisticRegression(max_iter=1000)
    meta_lr.fit(X_train_embed2, y_train)
    y_pred = meta_lr.predict(X_test_embed2)
    y_prob = meta_lr.predict_proba(X_test_embed2)[:, 1]
    results["Hybrid (LSTM + LR)"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob)
    }

    # Save for web
    os.makedirs("data", exist_ok=True)
    with open("data/compare_results.json", "w") as f:
        json.dump(results, f, indent=2)

    return results


# ------------------------------------------------------------
# 🔍 SHAP Feature Importance
# ------------------------------------------------------------
def compute_feature_importance():
    """Compute SHAP feature importances safely for Random Forest model."""
    import shap

    df = pd.read_csv("data/heart.csv")
    X = df.drop(columns=["target"])
    y = df["target"]

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X, y)

    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X)

    # --- Handle cases for different SHAP versions ---
    if isinstance(shap_values, list):
        shap_vals = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    else:
        shap_vals = shap_values

    # --- Convert to numpy array safely ---
    shap_vals = np.array(shap_vals)
    importances = np.mean(np.abs(shap_vals), axis=0)

    # --- Flatten and trim lengths ---
    importances = np.ravel(importances)
    feature_names = list(X.columns)
    min_len = min(len(importances), len(feature_names))
    importances = importances[:min_len]
    feature_names = feature_names[:min_len]

    # --- Now build the DataFrame safely ---
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values(by="importance", ascending=False)

    importance_df.to_csv("data/feature_importance.csv", index=False)
    print("✅ Feature importance saved to data/feature_importance.csv")

    return importance_df



# ------------------------------------------------------------
# 🧪 Run for testing
# ------------------------------------------------------------
if __name__ == "__main__":
    res = evaluate_models()
    for name, m in res.items():
        print(f"{name}: acc={m['accuracy']:.3f}, f1={m['f1']:.3f}, auc={m['roc_auc']:.3f}")




