"""Refit the boosted raw-score model of raw_gbm.py exactly (same subsample, parameters and seed) and save it, so later analyses
(reference_is.py, timing_all.py) use the same model without refitting (RESEARCH.md §1.4j J2, J5).
usage: gbm_fit_save.py RUN DEV_TAG   (writes runs/RUN/gbm_<dev>.joblib)
"""
import os, sys, time
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from evirest.evaluation.metrics import load_dump
from evirest import provenance
provenance.track()  # lineage sidecars <output>.prov.json

ROOT = "/root/sate"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from raw_gbm import features, PARAMS, CATEGORICAL, EPS  # noqa: E402


def main():
    run, dev = sys.argv[1], sys.argv[2]
    t0 = time.time()
    D = load_dump(f"{ROOT}/runs/{run}/dump_{dev}.npz")
    X = features(D)
    y = np.log(np.abs(D["xhat"] - D["x"]).astype(np.float64) + EPS)
    idx = np.random.default_rng(0).choice(len(y), min(len(y), 2_000_000), replace=False)
    model = HistGradientBoostingRegressor(categorical_features=CATEGORICAL, **PARAMS).fit(X[idx], y[idx])
    joblib.dump(model, f"{ROOT}/runs/{run}/gbm_{dev}.joblib")
    print("saved", run, dev, "n_iter", model.n_iter_, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
