"""Complete reference training code for the capstone demonstration.

All functions have explicit inputs. Importing this module never trains a model.
The reference uses the demonstration CSV. Students apply and justify their own
work using capstone_default.csv or another documented tabular classification task.
"""
from pathlib import Path
import hashlib
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import NUMERIC, CATEGORICAL, FEATURES, TARGET, TYPES, LIMITS, SEED, THRESHOLD, MODEL_VERSION


def validate_data(frame):
    """Validate the declared schema while preserving legitimate missing inputs."""
    expected = ["record_id"] + FEATURES + [TARGET]
    if list(frame.columns) != expected:
        raise ValueError(f"Expected ordered columns {expected}")
    if frame["record_id"].isna().any() or frame["record_id"].duplicated().any():
        raise ValueError("record_id must be present and unique")
    if frame[TARGET].isna().any() or set(frame[TARGET].unique()) != {0, 1}:
        raise ValueError("The target must contain both 0 and 1, with no missing labels")
    for field, (low, high) in LIMITS.items():
        values = pd.to_numeric(frame[field], errors="raise").dropna()
        if not np.isfinite(values).all() or not values.between(low, high).all():
            raise ValueError(f"{field} contains a nonfinite or out-of-range value")
    if not set(frame["machine_type"].dropna()).issubset(TYPES):
        raise ValueError("An undeclared machine_type was found")
    return {"rows": len(frame), "columns": len(frame.columns),
            "missing": frame.isna().sum().astype(int).to_dict(),
            "target_counts": {str(k): int(v) for k, v in frame[TARGET].value_counts().items()}}


def build_pipeline(estimator):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    category = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                         ("encode", OneHotEncoder(handle_unknown="ignore"))])
    preprocess = ColumnTransformer([("numeric", numeric, NUMERIC),
                                    ("category", category, CATEGORICAL)])
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def candidate_models(seed=81):
    """Declared order breaks exact CV ties. Candidate names encode settings."""
    candidates = [("dummy_prior", DummyClassifier(strategy="prior"))]
    candidates += [(f"logistic_C{c}", LogisticRegression(C=c, max_iter=2000))
                   for c in (0.1, 1.0, 10.0)]
    candidates += [(f"tree_depth{d}", DecisionTreeClassifier(max_depth=d,
                       min_samples_leaf=8, random_state=seed)) for d in (3, 6)]
    candidates += [(f"forest_leaf{leaf}", RandomForestClassifier(n_estimators=100,
                       min_samples_leaf=leaf, random_state=seed, n_jobs=1)) for leaf in (2, 8)]
    return [(name, build_pipeline(estimator)) for name, estimator in candidates]


def split_data(frame, seed=81):
    """Protect a stratified 25% holdout before learned preprocessing or selection."""
    train, test = train_test_split(frame, test_size=0.25, stratify=frame[TARGET], random_state=seed)
    assert set(train.record_id).isdisjoint(test.record_id)
    return train.copy(), test.copy()


def compare_candidates(train, seed=81):
    """Use the same three training folds for every candidate. Never accepts test."""
    cv = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(train[FEATURES], train[TARGET]))
    candidates = candidate_models(seed)
    rows = []
    for order, (name, pipeline) in enumerate(candidates):
        scores = cross_val_score(pipeline, train[FEATURES], train[TARGET], cv=cv,
                                 scoring="roc_auc", error_score="raise", n_jobs=1)
        rows.append({"candidate": name, "mean_cv_roc_auc": float(scores.mean()),
                     "sd_cv_roc_auc": float(scores.std()), "order": order,
                     **{f"fold_{i+1}": float(v) for i, v in enumerate(scores)}})
    table = pd.DataFrame(rows)
    selected = table.sort_values(["mean_cv_roc_auc", "order"], ascending=[False, True]).iloc[0]
    name = str(selected["candidate"])
    model = clone(dict(candidates)[name]).fit(train[FEATURES], train[TARGET])
    return model, name, table


def evaluation_report(model, X, y, threshold=THRESHOLD):
    """A single report on a frozen model. Class 1 means needs service."""
    positive_column = list(model.classes_).index(1)
    probability = model.predict_proba(X)[:, positive_column]
    prediction = (probability >= threshold).astype(int)
    return {"n": len(y), "positive_cases": int(np.sum(y)), "threshold": threshold,
            "roc_auc": float(roc_auc_score(y, probability)),
            "accuracy": float(accuracy_score(y, prediction)),
            "precision": float(precision_score(y, prediction, zero_division=0)),
            "recall": float(recall_score(y, prediction, zero_division=0)),
            "f1": float(f1_score(y, prediction, zero_division=0)),
            "log_loss": float(log_loss(y, np.column_stack([1-probability, probability]), labels=[0, 1])),
            "confusion_matrix": confusion_matrix(y, prediction, labels=[0, 1]).tolist()}


def summarize_training(train):
    """Statistics displayed by the app come only from the training partition."""
    hist_values = train.temperature_c.dropna().to_numpy()
    counts, edges = np.histogram(hist_values, bins=8)
    return {"rows": len(train), "positive_rate": float(train[TARGET].mean()),
            "missing": train[FEATURES].isna().sum().astype(int).to_dict(),
            "numeric": train[NUMERIC].describe().round(3).to_dict(),
            "temperature_histogram": {"counts": counts.tolist(), "edges": edges.round(2).tolist()},
            "population": "Training partition of a fictional equipment simulation"}


def save_release(model, selected_name, train, test_metrics, data_path, output, seed=81):
    """Persist a complete fitted pipeline and a readable metadata copy."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {"model_version": MODEL_VERSION, "selected_candidate": selected_name,
                "features": FEATURES, "target": TARGET, "positive_class": 1,
                "class_meanings": {"0": "routine", "1": "needs service"},
                "threshold": THRESHOLD, "seed": seed, "selection_metric": "mean training CV ROC-AUC",
                "split": "stratified 75% training / 25% final test",
                "dataset_sha256": hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
                "dataset_filename": Path(data_path).name,
                "training_summary": summarize_training(train), "final_test": test_metrics,
                "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                             "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__}}
    model_file = output / "model.joblib"
    joblib.dump({"pipeline": model, "metadata": metadata}, model_file)
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model_file, metadata


def monitor_numeric(reference, current, fields=NUMERIC):
    """Descriptive shifts, without labels, do not establish predictive degradation."""
    rows = []
    for field in fields:
        ref, cur = reference[field], current[field]
        sd = float(ref.std(ddof=0))
        shift = float((cur.mean() - ref.mean()) / sd) if sd > 0 else None
        delta_missing = float(cur.isna().mean() - ref.isna().mean())
        rows.append({"feature": field, "reference_mean": float(ref.mean()),
                     "current_mean": float(cur.mean()), "reference_sd": sd,
                     "standardized_mean_shift": shift, "missing_rate_change": delta_missing,
                     "review_flag": bool((shift is not None and abs(shift) > 0.5)
                                          or abs(delta_missing) > 0.05)})
    return pd.DataFrame(rows)
