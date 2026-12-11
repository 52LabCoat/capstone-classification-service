"""Initial contracts. Add tests for your actual validation/persistence/dashboard decisions."""
import unittest
import numpy as np
import joblib
import pandas as pd
from fastapi.testclient import TestClient
from src.config import MODEL, FEATURES
from src.service import create_app

class ServiceContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(create_app(MODEL))
        cls.bundle = joblib.load(MODEL)  # only this project's locally created artifact
        cls.payload = dict(temperature_c=70.0,vibration_mm_s=3.0,pressure_kpa=270.0,
                           hours_since_service=1000.0,load_percent=60.0,machine_type='pump')
    def test_health(self):
        response=self.client.get('/health'); self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()['model_version'],self.bundle['metadata']['model_version'])
    def test_prediction_agrees(self):
        response=self.client.post('/predict',json=self.payload);self.assertEqual(response.status_code,200)
        pipeline=self.bundle['pipeline']; column=list(pipeline.classes_).index(1)
        direct=pipeline.predict_proba(pd.DataFrame([self.payload],columns=FEATURES))[0,column]
        self.assertTrue(np.isclose(response.json()['probability_needs_service'],direct))
    def test_missing_and_wrong_type_rejected(self):
        missing=self.payload.copy();missing.pop('temperature_c')
        self.assertEqual(self.client.post('/predict',json=missing).status_code,422)
        wrong={**self.payload,'temperature_c':'hot'}
        self.assertEqual(self.client.post('/predict',json=wrong).status_code,422)
    def test_dashboard(self):
        response=self.client.get('/dashboard');self.assertEqual(response.status_code,200)
        self.assertIn('text/html',response.headers['content-type'])
        self.assertIn(str(self.bundle['metadata']['model_version']),response.text)

if __name__=='__main__': unittest.main()
