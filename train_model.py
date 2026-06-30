"""
train_model.py
----------------
Trains a RandomForest classifier on heart disease data and saves:
  - model.pkl      (trained model)
  - scaler.pkl      (feature scaler)
  - metrics.json    (accuracy, etc. for the dashboard)

NOTE: If you have your own CSV (e.g. the original UCI Heart Disease dataset
from your earlier project), just replace `generate_synthetic_data()` with
`pd.read_csv("your_file.csv")` — keep the same 13 column names below.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import json

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

def generate_synthetic_data(n=1000, seed=42):
    """Generates data with realistic ranges + correlations so the model
    actually learns meaningful patterns (not random noise)."""
    rng = np.random.default_rng(seed)

    age = rng.integers(29, 77, n)
    sex = rng.integers(0, 2, n)                      # 1 = male, 0 = female
    cp = rng.integers(0, 4, n)                        # chest pain type
    trestbps = rng.integers(94, 200, n)                # resting blood pressure
    chol = rng.integers(126, 564, n)                   # cholesterol
    fbs = rng.integers(0, 2, n)                        # fasting blood sugar > 120
    restecg = rng.integers(0, 3, n)
    thalach = rng.integers(71, 202, n)                 # max heart rate achieved
    exang = rng.integers(0, 2, n)                      # exercise induced angina
    oldpeak = np.round(rng.uniform(0, 6.2, n), 1)
    slope = rng.integers(0, 3, n)
    ca = rng.integers(0, 4, n)                         # major vessels colored
    thal = rng.integers(0, 3, n)

    # Build a risk score from known real-world risk factors, then convert to
    # probability so the dataset has genuine learnable signal.
    risk = (
        0.03 * (age - 50)
        + 0.8 * sex
        + 0.5 * cp
        + 0.015 * (trestbps - 130)
        + 0.01 * (chol - 240)
        + 0.3 * fbs
        - 0.02 * (thalach - 150)
        + 0.9 * exang
        + 0.4 * oldpeak
        + 0.5 * ca
        + 0.3 * thal
    )
    prob = 1 / (1 + np.exp(-risk / 3))
    target = (rng.uniform(0, 1, n) < prob).astype(int)

    df = pd.DataFrame({
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
        "target": target
    })
    return df


def main():
    df = generate_synthetic_data()
    X = df[FEATURES]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=300, max_depth=6, random_state=42, class_weight="balanced"
    )
    model.fit(X_train_scaled, y_train)

    preds = model.predict(X_test_scaled)
    probs = model.predict_proba(X_test_scaled)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, preds) * 100, 2),
        "precision": round(precision_score(y_test, preds) * 100, 2),
        "recall": round(recall_score(y_test, preds) * 100, 2),
        "f1_score": round(f1_score(y_test, preds) * 100, 2),
        "roc_auc": round(roc_auc_score(y_test, probs) * 100, 2),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    joblib.dump(model, "model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("Training complete. Metrics:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
