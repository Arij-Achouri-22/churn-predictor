import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import pickle
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

from preprocess import (load_and_clean, encode_features, add_features,
                        get_features_and_target, split_and_scale)


def train_and_evaluate(data_path="../data/telco_churn.csv",
                       models_dir="../models"):
    os.makedirs(models_dir, exist_ok=True)

    # ── Pipeline ──────────────────────────────────────────────────
    df = load_and_clean(data_path)
    df = encode_features(df)
    df = add_features(df)

    # Sanity check — no strings left
    non_numeric = df.select_dtypes(exclude=["number"]).columns.tolist()
    if non_numeric:
        raise ValueError(f"Non-numeric columns still present: {non_numeric}")

    X, y = get_features_and_target(df)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)

    print(f"Train size: {len(X_train)}  |  Test size: {len(X_test)}")
    print(f"Churn rate in test: {y_test.mean():.1%}\n")

    # ── Models ────────────────────────────────────────────────────
    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=5,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "logistic_regression": LogisticRegression(
            C=0.1, max_iter=1000, class_weight="balanced", random_state=42
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=4,
            subsample=0.8, random_state=42
        ),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        auc    = roc_auc_score(y_test, y_prob)

        print(f"{'─'*40}")
        print(f"  {name}")
        print(f"  AUC-ROC : {auc:.4f}")
        print(classification_report(y_test, y_pred, target_names=["No Churn","Churn"]))

        path = os.path.join(models_dir, f"{name}.pkl")
        with open(path, "wb") as f:
            pickle.dump(model, f)
        print(f"  saved → {path}\n")

    with open(os.path.join(models_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    print("scaler saved → models/scaler.pkl")
    print("\nAll done ✓")


if __name__ == "__main__":
    train_and_evaluate()
