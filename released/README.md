# Released model

`model.joblib` is the model the API serves: XGBoost without balances, ranked by expected loss, trained on
PaySim. Its version is the start of the file's SHA-256, shown by `GET /health`.

Training writes to `models/`, never here. To release a newly trained model, run `make release-model`, update
the expected values in `tests/test_released_model.py`, and commit both.

Loading a joblib file runs code, so only use one you trust.
