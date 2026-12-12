# Equipment service classifier (AIML1013 capstone)

A classification system that reads six measurements from a fictional machine and returns the probability that the machine needs service. It is trained and tested locally, served by a small web API with a data-connected dashboard, and deployed to AWS by a GitHub Actions pipeline. All data are a fictional simulation. Nothing here supports a real maintenance or safety decision.

- Author: Peter O'Loughlin
- GitHub repository: https://github.com/52LabCoat/capstone-classification-service
- Deployed URL: http://100.53.182.132 (use `http://`, not `https://`)
- Deployment: releases 1, 2 and 3 were deployed through GitHub Actions (commits `ab96405` and `c25c48b` on 11 December 2026, and `b38103c` on 12 December 2026).
- Teardown status: torn down on 12 December 2026 after the video was recorded. The EC2 instance, EBS volume, ECR repository and S3 bucket were deleted (see `reports/teardown_evidence.txt`). The public URL is now offline.
- Model version: `capstone-oloughlin-1`

## Dataset

`data/capstone_default.csv` is the course-supplied simulation: 1,200 rows, 5 numeric measurements, `machine_type`, an identifier `record_id` (not a predictor) and the target `needs_service` (1 = needs service, 0 = routine). It contains no real people, organizations or machines. SHA-256: `3743b8103ec702b1c96093264ed1dbab158458749e8152baa701caf4cb9b9ad2`. Some predictor values are missing on purpose (36 per predictor).

## Setup and commands

Tested with Python 3.12.12 (the Docker image also uses Python 3.12). Run these from this folder in a terminal (Git Bash on Windows):

```bash
python -m venv .venv
source .venv/Scripts/activate        # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

python -m src.train                  # trains and saves artifacts/model.joblib and artifacts/metadata.json
python run_checks.py                 # runs all automated tests (15 should pass)
python app.py                        # starts the service at http://127.0.0.1:8000
```

To open the notebook, open `analysis.ipynb` in VS Code and choose the `.venv` in this folder as the kernel, then use Run All.

Only load a model file you created yourself: loading `joblib` files can run code.

## API routes

| Route | Purpose |
|---|---|
| `GET /health` | status and model version |
| `GET /model-info` | features, threshold, class meanings, metrics |
| `POST /predict` | probability that a machine needs service |
| `GET /dashboard` | HTML page with training statistics, a chart and saved final-test scores |
| `GET /release` | the Git commit the running service was built from |

Example request (`example_request.json`):

```json
{"temperature_c": 70.0, "vibration_mm_s": 3.0, "pressure_kpa": 270.0,
 "hours_since_service": 1000.0, "load_percent": 60.0, "machine_type": "pump"}
```

```bash
curl -X POST http://100.53.182.132/predict -H "Content-Type: application/json" -d @example_request.json
```

Response: `{"prediction":0,"probability_needs_service":0.1178...,"model_version":"capstone-oloughlin-1"}`.

Missing-value policy: a field may be `null` (the saved pipeline fills it), but it may not be left out. Numbers must be finite and inside the documented ranges, `machine_type` must be `compressor`, `fan` or `pump`, and extra fields are rejected with HTTP 422.

## Where the evidence is

| Rubric criterion | Evidence |
|---|---|
| Problem framing and provenance | `analysis.ipynb` section 1; `reports/Decision_Report.md` sections 1-2 |
| Data validation and EDA | `analysis.ipynb` sections 2-3; `reports/data_audit.json`, `reports/training_eda.png`, `reports/training_rows.csv` |
| Leakage-safe modeling and evaluation | `analysis.ipynb` sections 4-5; `reports/cv_results.csv`, `reports/final_confusion_matrix.png`, `reports/train_ids.csv`, `reports/test_ids.csv`; `reports/Decision_Report.md` sections 3-5 |
| Modular training and inference | `src/` (config, entities, components, pipelines, train, service); `artifacts/model.joblib`, `artifacts/metadata.json`; `tests/test_pipeline.py` (reload test) |
| Cloud API and dashboard | `reports/aws_public_checks_release1.txt` (public GET, POST and a rejected request); `reports/dashboard.html`; `analysis.ipynb` section 6 |
| Executed tests and AWS CI/CD | `reports/local_checks.txt`; `.github/workflows/deploy.yml`; `reports/Evidence_Status.md`; `reports/aws_release2_identity.txt` (changed release identity); screenshots in `reports/screenshots/`; teardown record in `reports/teardown_evidence.txt` |
| Monitoring and maintenance | `analysis.ipynb` section 8; `reports/monitoring_results.csv`, `reports/monitoring_shift.png`; `reports/Decision_Report.md` section 9 |
| Video and reproducibility | `Capstone_Walkthrough.mp4` (or `VIDEO_LINK.txt`); this README; `reports/execution_status.json` |

## Project layout

- `src/config.py` settings, `src/entities.py` release record, `src/components.py` reusable steps, `src/pipelines.py` training and prediction orchestration, `src/train.py` training entry point, `src/service.py` web service (never trains).
- `app.py` runs the service and adds `/release`; `smoke.py` checks a running service; `deploy.py` deploys to EC2.
- `Dockerfile`, `.dockerignore`, `.github/workflows/deploy.yml` build, test and deploy.
- `tests/` and `run_checks.py` automated checks.

## Limitations

- The data are simulated, so results say nothing about real equipment.
- At the fixed 0.50 threshold the model catches only 16 of the 55 service-needed test rows (recall 0.29). ROC-AUC on the test set is 0.80.
- The monitoring comparison uses a controlled synthetic shift, not live data. No valid current labels exist, so current performance cannot be estimated.
- The AWS lab is temporary. After teardown the public URL is offline and the recorded video and evidence files are the proof of the deployment.

## Attribution and assistance

Built from the course starter, reference code, tests, deployment files and dataset. I used Claude to help read the assignment, adapt the reference code, set up and debug AWS and GitHub, and draft first versions of the written explanations. I ran all code myself and checked the results against my own outputs.
