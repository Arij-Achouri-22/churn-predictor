import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def load_and_clean(filepath):
    df = pd.read_csv(filepath)

    # Drop customerID
    df = df.drop(columns=["customerID"])

    # Fix TotalCharges — stored as string, spaces for new customers (tenure=0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)   # pandas CoW-safe

    # Convert target to binary
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    return df


def encode_features(df):
    df = df.copy()

    # gender
    df["gender"] = df["gender"].map({"Male": 1, "Female": 0})

    # Simple Yes/No binaries
    for col in ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
        df[col] = df[col].map({"Yes": 1, "No": 0})

    # 3-value categoricals — treat "No X service" same as "No"
    three_val_cols = [
        "MultipleLines", "OnlineSecurity", "TechSupport",
        "OnlineBackup", "DeviceProtection", "StreamingTV", "StreamingMovies"
    ]
    for col in three_val_cols:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0,
                                    "No phone service": 0,
                                    "No internet service": 0})

    # InternetService — one-hot (3 levels, drop first to avoid multicollinearity)
    df = pd.get_dummies(df, columns=["InternetService"], drop_first=False)
    # Rename for clarity
    rename = {}
    for c in df.columns:
        if c.startswith("InternetService_"):
            rename[c] = c.replace("InternetService_", "Internet_").replace(" ", "_")
    df = df.rename(columns=rename)

    # Contract — ordinal (month < 1yr < 2yr = increasing loyalty)
    df["Contract"] = df["Contract"].map({
        "Month-to-month": 0, "One year": 1, "Two year": 2
    })

    # PaymentMethod — one-hot
    df = pd.get_dummies(df, columns=["PaymentMethod"], drop_first=False)
    rename2 = {}
    for c in df.columns:
        if c.startswith("PaymentMethod_"):
            rename2[c] = c.replace("PaymentMethod_", "Pay_").replace(" ", "_").replace("(", "").replace(")", "")
    df = df.rename(columns=rename2)

    # Cast all bool columns (from get_dummies) to int so sklearn is happy
    bool_cols = df.select_dtypes(include="bool").columns
    df[bool_cols] = df[bool_cols].astype(int)

    return df


def add_features(df):
    df = df.copy()

    # Avg monthly spend over lifetime
    df["avg_monthly"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / df["tenure"],
        df["MonthlyCharges"]
    )

    # Tenure group: 0=newest … 3=oldest (newest churn most)
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 72],
        labels=[0, 1, 2, 3],
        include_lowest=True
    ).astype(int)

    # High bill flag
    df["high_bill"] = (df["MonthlyCharges"] > df["MonthlyCharges"].median()).astype(int)

    return df


def get_features_and_target(df):
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    return X, y


def split_and_scale(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "avg_monthly"]
    X_train = X_train.copy()
    X_test  = X_test.copy()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols]  = scaler.transform(X_test[num_cols])

    return X_train, X_test, y_train, y_test, scaler
