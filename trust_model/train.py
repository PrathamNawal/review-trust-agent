"""Fit the review model on reviews dated up to 2013-12-31 and save it for the app.

    python -m trust_model.train

The saved file records the library versions, code and data it was made from. `load()` returns
None when any of them differ, so the app fits a fresh model instead of trusting a stale file.
"""

import hashlib
import pickle
import platform

import lightgbm
import numpy as np
import pandas as pd
import scipy
import sklearn

from trust_model.data import DEV_END, ROOT, Data

MODEL_FILE = ROOT / "trust_model" / "model.pkl"
MAX_BYTES = 10 * 1024 * 1024  # larger than this is not committed


def fingerprint() -> dict:
    digest = hashlib.sha256()
    # only the files that shape a fitted model: editing evaluation code must not discard it
    sources = [ROOT / "trust_model" / f"{name}.py" for name in ("data", "features", "metrics", "model", "text")]
    for path in (*sources, ROOT / "data" / "full_index.pkl.gz", ROOT / "data" / "sample.csv"):
        if path.exists():
            digest.update(path.read_bytes())
    return {
        "python": ".".join(platform.python_version_tuple()[:2]),
        "numpy": np.__version__, "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
        "lightgbm": lightgbm.__version__,
        "code_and_data": digest.hexdigest(),
    }


def build(data) -> dict:
    from trust_model.model import TrustModel

    split = data._split("app", DEV_END, pd.Index([], dtype="int64"))
    model = TrustModel()
    model.fit(data, split)
    # The past reviews a new score is ranked against: those with true reviewer history.
    reference = np.sort(np.asarray(model.score(data, split.train), dtype=float))
    return {"model": model, "reference": reference, "training_ids": frozenset(split.train_text)}


def save(bundle, path=None):
    (path or MODEL_FILE).write_bytes(pickle.dumps({"made_with": fingerprint(), "bundle": pickle.dumps(bundle)}))


def load(path=None):
    """The saved bundle, or None if it is missing, unreadable or made with something else."""
    try:
        saved = pickle.loads((path or MODEL_FILE).read_bytes())
        if saved["made_with"] != fingerprint():
            return None
        return pickle.loads(saved["bundle"])
    except Exception:
        return None


if __name__ == "__main__":
    save(build(Data.load()))
    size = MODEL_FILE.stat().st_size
    print(f"Saved {MODEL_FILE} ({size / 1e6:.2f} MB)")
    if size > MAX_BYTES:
        raise SystemExit("Over 10 MB: do not commit it; the app will fit the model on first use.")
