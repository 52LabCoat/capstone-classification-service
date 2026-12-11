import json,unittest
from pathlib import Path
from fastapi.testclient import TestClient
from app import app

class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(app)
        self.root=Path(__file__).resolve().parents[1]
        self.payload=json.loads((self.root/'example_request.json').read_text())
        self.expected=json.loads((self.root/'expected_prediction.json').read_text())
    def test_prediction_matches_saved_direct_result(self):
        r=self.client.post('/predict',json=self.payload)
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()['prediction'],self.expected['prediction'])
        self.assertEqual(r.json()['model_version'],self.expected['model_version'])
        self.assertAlmostEqual(r.json()['probability_needs_service'],self.expected['probability_needs_service'],places=8)
    def test_invalid_input(self):
        for bad in [{},{**self.payload,'temperature_c':'hot'},{**self.payload,'temperature_c':999}]:
            self.assertEqual(self.client.post('/predict',json=bad).status_code,422)
    def test_dashboard_and_health(self):
        self.assertEqual(self.client.get('/health').status_code,200)
        self.assertIn(self.expected['model_version'],self.client.get('/dashboard').text)
        self.assertIn('commit',self.client.get('/release').json())
