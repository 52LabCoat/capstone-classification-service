"""Data contract, persistence, leakage and serving guards."""
import hashlib, json, subprocess, sys, unittest
from unittest import mock
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline
from src.config import ROOT, DATA, MODEL, METADATA, FEATURES, TARGET, THRESHOLD, MODEL_VERSION, SEED
from src.components import validate_data, split_data
from src.pipelines import predict_frame
from src.service import create_app

PAYLOAD = json.loads((ROOT / 'example_request.json').read_text())


class DataContract(unittest.TestCase):
    def test_default_data_passes_schema_audit(self):
        audit = validate_data(pd.read_csv(DATA))
        self.assertEqual(audit['rows'], 1200)
        self.assertEqual(set(audit['target_counts']), {'0', '1'})

    def test_bad_target_or_duplicate_id_is_rejected(self):
        frame = pd.read_csv(DATA)
        bad_target = frame.copy(); bad_target.loc[0, TARGET] = 2
        with self.assertRaises(ValueError):
            validate_data(bad_target)
        duplicate = frame.copy(); duplicate.loc[1, 'record_id'] = duplicate.loc[0, 'record_id']
        with self.assertRaises(ValueError):
            validate_data(duplicate)

    def test_holdout_is_separate_and_complete(self):
        frame = pd.read_csv(DATA)
        train, test = split_data(frame, seed=SEED)
        self.assertTrue(set(train.record_id).isdisjoint(test.record_id))
        self.assertEqual(len(train) + len(test), len(frame))


class SavedRelease(unittest.TestCase):
    def test_metadata_matches_config_and_data(self):
        meta = json.loads(METADATA.read_text())
        self.assertEqual(meta['model_version'], MODEL_VERSION)
        self.assertEqual(meta['threshold'], THRESHOLD)
        self.assertEqual(meta['features'], FEATURES)
        self.assertEqual(meta['dataset_sha256'], hashlib.sha256(DATA.read_bytes()).hexdigest())

    def test_fresh_process_reload_agrees_with_saved_prediction(self):
        expected = json.loads((ROOT / 'expected_prediction.json').read_text())
        code = ("import json,sys,pandas as pd; from src.pipelines import predict_frame; "
                "from src.config import MODEL; r=json.load(open('example_request.json')); "
                "print(predict_frame(pd.DataFrame([r]),MODEL).iloc[0]['probability_needs_service'])")
        out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertAlmostEqual(float(out.stdout.strip()), expected['probability_needs_service'], places=8)


class ServingGuards(unittest.TestCase):
    def test_serving_never_trains(self):
        with mock.patch.object(Pipeline, 'fit', side_effect=AssertionError('training during serving')):
            client = TestClient(create_app(MODEL))
            self.assertEqual(client.post('/predict', json=PAYLOAD).status_code, 200)

    def test_extra_field_and_bad_category_rejected_but_null_allowed(self):
        client = TestClient(create_app(MODEL))
        self.assertEqual(client.post('/predict', json={**PAYLOAD, 'unexpected': 1}).status_code, 422)
        self.assertEqual(client.post('/predict', json={**PAYLOAD, 'machine_type': 'turbine'}).status_code, 422)
        self.assertEqual(client.post('/predict', json={**PAYLOAD, 'temperature_c': None}).status_code, 200)

    def test_dashboard_values_come_from_saved_metadata(self):
        meta = json.loads(METADATA.read_text())
        page = TestClient(create_app(MODEL)).get('/dashboard').text
        self.assertIn(f"{meta['training_summary']['rows']} rows", page)
        self.assertIn(f"{meta['final_test']['roc_auc']:.3f}", page)


if __name__ == '__main__':
    unittest.main()
