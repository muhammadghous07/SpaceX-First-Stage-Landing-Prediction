"""
Load data/spacex_launches.csv, preprocess, train models, evaluate
"""

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib

DATA_CSV = "data/spacex_launches.csv"
OUT_MODEL = "models/best_model.joblib"
os.makedirs("models", exist_ok=True)


def load_and_prepare():
    # Removed infer_datetime_format (no longer needed in new pandas)
    df = pd.read_csv(DATA_CSV, parse_dates=["date"])
    # keep only rows with explicit label (landing_attempt info)
    df = df[df["landing_success_any"].notnull()].copy()
    # convert to integers
    df["target"] = df["landing_success_any"].astype(int)
    # basic feature engineering:
    df["total_payload_mass_kg"] = pd.to_numeric(df["total_payload_mass_kg"], errors="coerce")
    df["num_payloads"] = pd.to_numeric(df["num_payloads"], errors="coerce").fillna(0).astype(int)
    df["num_cores"] = pd.to_numeric(df["num_cores"], errors="coerce").fillna(0).astype(int)
    df["core_flights_mean"] = pd.to_numeric(df["core_flights_mean"], errors="coerce")
    # example of adding year
    df["year"] = pd.DatetimeIndex(df["date"]).year
    return df


def build_pipeline(num_features, cat_features):
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        # ✅ updated for scikit-learn >= 1.2
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipeline, num_features),
        ("cat", cat_pipeline, cat_features)
    ])
    return preprocessor


def main():
    df = load_and_prepare()
    # choose features
    num_features = ["total_payload_mass_kg", "num_payloads", "num_cores", "core_flights_mean", "year"]
    cat_features = ["orbit", "launchpad_name", "rocket_name"]
    X = df[num_features + cat_features]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=42
    )
    preprocessor = build_pipeline(num_features, cat_features)

    # RandomForest with GridSearch
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("clf", rf)
    ])

    param_grid = {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [5, 10, None],
        "clf__min_samples_split": [2, 5]
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gs = GridSearchCV(pipe, param_grid, cv=cv, scoring="f1", n_jobs=-1, verbose=2)
    print("Starting GridSearchCV (this may take a few minutes)...")
    gs.fit(X_train, y_train)

    print("Best params:", gs.best_params_)
    best = gs.best_estimator_

    # Evaluate on test
    y_pred = best.predict(X_test)
    y_proba = best.predict_proba(X_test)[:, 1] if hasattr(best, "predict_proba") else None
    print("Test classification report:")
    print(classification_report(y_test, y_pred))
    if y_proba is not None:
        print("ROC AUC:", roc_auc_score(y_test, y_proba))

    # Store model
    joblib.dump(best, OUT_MODEL)
    print("Saved model to", OUT_MODEL)

    # Feature importances (if available)
    try:
        cat_ohe = best.named_steps["preprocessor"].named_transformers_["cat"].named_steps["ohe"]
        cat_cols = cat_ohe.get_feature_names_out(cat_features)
        feature_names = num_features + list(cat_cols)
        importances = best.named_steps["clf"].feature_importances_
        fi = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)
        print("Feature importances (top 10):")
        for k, v in fi[:10]:
            print(k, round(v, 4))
    except Exception as e:
        print("Could not compute feature importances:", e)


if __name__ == "__main__":
    main()

    