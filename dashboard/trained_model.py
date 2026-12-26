"""The trained review model as a third architecture. It runs locally and needs no API key.

It ranks a review against past reviews. That rank is not a probability of fraud, and every
result goes to a person.
"""

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.agent_architectures import register_architecture
from dashboard.evidence import CARD_KEYS, build_time_aware_evidence
from dashboard.live_agent import get_toolbox

NAME = "trained"
PROVIDER, MODEL_ID = "local", "trust-model"
WAITING = ("Getting the trained model ready. If no saved copy matches this computer, it is trained "
           "once from the bundled data, which can take 15 minutes or more…")
TRAINING_NOTE = ("This review was part of the model's training data, so this result is not a fair "
                 "test of the model.")


@st.cache_resource(show_spinner=WAITING)
def load_model():
    from trust_model import train
    from trust_model.data import Data

    data = Data.load()
    return data, train.load() or train.build(data)


def _raises(direction):
    if isinstance(direction, str):
        return direction.strip().lower().startswith(("+", "up", "rais", "increas", "higher", "toward"))
    return direction > 0


def run_trained_investigation_stream(review, config):
    try:
        yield {"type": "turn", "turn": 0}
        data, bundle = load_model()
        review_id = int(review["review_id"])
        if review_id not in data.index.index:
            yield {"type": "error", "message": "The trained model can only score reviews in the bundled data."}
            return
        model = bundle["model"]
        score = float(np.asarray(model.score(data, pd.Index([review_id])))[0])
        reasons = sorted(model.explain(data, review_id), key=lambda r: abs(r[2]), reverse=True)[:3]

        # Context for the person. The model works from its own measurements of the same history.
        for key, result in build_time_aware_evidence(get_toolbox(), review).items():
            yield {"type": "tool_call", "turn": 0, "tool": CARD_KEYS[key], "input": {}, "result": result}

        percentile = min(99, int(100 * np.mean(bundle["reference"] < score)))
        plain = [f"{text} ({'raises' if _raises(direction) else 'lowers'} the ranking)"
                 for text, direction, _ in reasons]
        in_training = review_id in bundle["training_ids"]
        parts = [f"Ranked higher than {percentile}% of past reviews. This is a ranking, not a "
                 "probability of fraud.",
                 "Top reasons: " + "; ".join(plain) + "." if plain else "",
                 TRAINING_NOTE if in_training else "",
                 "A person must make the final call."]
        yield {
            "type": "final",
            "predicted_filtered": bool(score >= model.cutoff),
            "confidence": None,
            "confidence_calibrated": False,
            "primary_signal": reasons[0][0] if reasons else "Trained model",
            "reasoning": " ".join(p for p in parts if p),
            "turns_used": 1,
            "rank_percentile": percentile,
            "reasons": plain,
            "in_training": in_training,
            "model": MODEL_ID,
        }
    except Exception as exc:
        yield {"type": "error", "message": f"The trained model failed ({type(exc).__name__}: {exc})."}


register_architecture(NAME, run_trained_investigation_stream)
