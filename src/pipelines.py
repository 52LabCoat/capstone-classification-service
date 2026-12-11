"""Orchestrate stages. Importing this module must not train or write files."""
import json
import joblib
import pandas as pd
from .config import DATA, ARTIFACT_DIR, METADATA, FEATURES, TARGET, SEED, THRESHOLD
from .components import (validate_data, split_data, compare_candidates,
                         evaluation_report, save_release)
from .entities import Release

REPORTS = ARTIFACT_DIR.parent / 'reports'

def train_release():
    """Load -> validate -> protect holdout -> compare -> freeze -> test once -> save."""
    frame = pd.read_csv(DATA)
    audit = validate_data(frame)
    train, test = split_data(frame, seed=SEED)
    model, selected_name, cv_table = compare_candidates(train, seed=SEED)
    final_metrics = evaluation_report(model, test[FEATURES], test[TARGET], threshold=THRESHOLD)
    model_file, metadata = save_release(model, selected_name, train, final_metrics, DATA, ARTIFACT_DIR, seed=SEED)
    REPORTS.mkdir(exist_ok=True)
    cv_table.to_csv(REPORTS / 'cv_results.csv', index=False)
    (REPORTS / 'data_audit.json').write_text(json.dumps(audit, indent=2))
    train[['record_id']].to_csv(REPORTS / 'train_ids.csv', index=False)
    test[['record_id']].to_csv(REPORTS / 'test_ids.csv', index=False)
    return Release(model_file, METADATA, metadata['model_version'])

def predict_frame(frame, model_path):
    """Predict from the saved complete pipeline. Only load a file you created yourself."""
    bundle = joblib.load(model_path)
    pipeline, metadata = bundle['pipeline'], bundle['metadata']
    positive = list(pipeline.classes_).index(1)
    probability = pipeline.predict_proba(frame[metadata['features']])[:, positive]
    return pd.DataFrame({'probability_needs_service': probability,
                         'prediction': (probability >= metadata['threshold']).astype(int)},
                        index=frame.index)