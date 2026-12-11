"""Create expected_prediction.json from a DIRECT prediction with the saved model."""
import json
import pandas as pd
from src.pipelines import predict_frame
from src.config import MODEL, METADATA

request = json.loads(open('example_request.json').read())
result = predict_frame(pd.DataFrame([request]), MODEL).iloc[0]
expected = {'prediction': int(result['prediction']),
            'probability_needs_service': float(result['probability_needs_service']),
            'model_version': json.loads(METADATA.read_text())['model_version']}
json.dump(expected, open('expected_prediction.json', 'w'), indent=2)
print(expected)
