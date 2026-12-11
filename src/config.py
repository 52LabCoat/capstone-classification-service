"""Central choices. Explain changes in the decision report."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'capstone_default.csv'
ARTIFACT_DIR = ROOT / 'artifacts'
MODEL = ARTIFACT_DIR / 'model.joblib'
METADATA = ARTIFACT_DIR / 'metadata.json'
SEED = 81
NUMERIC = ['temperature_c','vibration_mm_s','pressure_kpa','hours_since_service','load_percent']
CATEGORICAL = ['machine_type']
FEATURES = NUMERIC + CATEGORICAL
TARGET = 'needs_service'
THRESHOLD = 0.5
MODEL_VERSION = 'capstone-oloughlin-1'
TYPES = ["compressor", "fan", "pump"]
LIMITS = {"temperature_c": (-20, 160), "vibration_mm_s": (0, 60),
          "pressure_kpa": (0, 1000), "hours_since_service": (0, 30000),
          "load_percent": (0, 100)}