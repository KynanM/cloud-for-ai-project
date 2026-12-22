# Overbooking per hotel night

Advice k: how many extra rooms a hotel may sell per night, based on cancellation probabilities.
Everything in this repository is written in English. Older Dutch names are being translated in
separate pull requests: do not rename them inside another change. The report in `rapport/` stays Dutch.

## Commands
```bash
pip install --require-hashes -r requirements-dev.lock
python -m src.train                      # about 10 s, writes models/ if the gates pass
ruff check . && ruff format --check .
pytest -m "not traag" -q                 # fast; CI runs everything
uvicorn src.serving.api:app --port 8000  # /docs and /health
```
Windows: `.\.venv\Scripts\python.exe` instead of `python`.

## Where things are
- `src/predict.py`, `voer_job_uit()`: the only place where the advice is computed
- `src/schema.py`: the input rules; the API follows them
- `src/serving/`: API, monitoring and drift
- `src/onderzoek/` and `benchmarks/`: deliberate extension. Do not remove; the core and the API do not depend on them
- `configs/default.yaml`: all settings
- `docs/defense.md`: every choice with its reason

## Rules
- Choose the simplest solution that meets the assignment. No new layer or dependency without a requirement.
- The split is in time. A feature is known 30 days before arrival. Never choose on the test set.
- Ask first before changing the model, features, threshold, API fields or a figure in the report.
- MLflow: standard functions, one run per model, local SQLite. Never in the image.
- Every figure in a text comes from a measurement with a source.
- One task, one branch, one pull request to `main`. Kynan merges. Never push to `main`.
- When you make a choice, update `docs/defense.md` in the same pull request.
- No Co-Authored-By, session link or "Generated with" in commits and pull requests. AI use is declared in the AI appendix.
