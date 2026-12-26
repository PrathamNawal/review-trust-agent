"""The one scoring of the 2014 rows, run by the lead after the design is frozen in a commit.

    python -m trust_model.final_eval

It refuses to run if its report already exists or the git tree is not clean. Nothing is chosen on 2014
data: each model is fitted on reviews up to 2013, and the baselines' cutoffs come from the development
folds by the same rule TrustModel uses for its own `cutoff`, so the paired comparison is like for like. Models are handed data with every 2014+ label blanked.
"""

import json
import subprocess
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from trust_model.data import DEV_END, ROOT, Data
from trust_model.metrics import bootstrap_interval, paired_bootstrap, summary

REPORT = "experiments/trained-model-final.json"
FLOOR = 0.85
MAIN = "TrustModel"
NOTES = [
    "`filtered` is Yelp's own filter outcome, not proven fraud.",
    "A was already scored by two earlier experiments, so it is not fresh.",
    "B's reviewers are a subset of A's and labels mostly go by reviewer, so B is not independent evidence.",
    "The baselines use business history, which in this trimmed index carries information about later reviews.",
    "B has a lower filtered share than the real mix: use it to compare models, not as real-world accuracy.",
    "Intervals are 95% bootstrap intervals resampling reviewers. A difference counts only if its interval excludes zero.",
]


def _recall(y, flag):
    return float(flag[y == 1].mean())


def _precision(y, flag):
    return float(y[flag == 1].mean()) if flag.any() else float("nan")


def _accuracy(y, flag):
    return float((y == flag).mean())


def _queue(y, flag):
    return float(flag.mean())


RANK = {"auroc": roc_auc_score, "average_precision": average_precision_score}
AT_CUTOFF = {"recall": _recall, "precision": _precision, "accuracy": _accuracy, "queue_share": _queue}


def default_models():
    """{name: factory}. A model with a `cutoff` attribute uses it; the others get one from the dev folds."""
    from trust_model.baseline import Baseline
    from trust_model.model import TrustModel
    return {MAIN: TrustModel, "baseline39": partial(Baseline, "baseline39"), "baseline17": partial(Baseline, "baseline17")}


def development_cutoff(factory, data):
    """TrustModel's cutoff rule (model.pick_cutoff) on the pooled scores of the forward development folds."""
    labels, scores = [], []
    for split in data.folds():
        scores.append(factory().fit(data, split).score(data, split.test))
        labels.append(data.labels(split.test).to_numpy())
    from trust_model.model import pick_cutoff
    return pick_cutoff(np.concatenate(labels), np.concatenate(scores))


def _refuse_if_unsafe(root, report):
    if report.exists():
        raise SystemExit(f"Refusing to run: {report} exists. The 2014 rows are scored once.")
    git = subprocess.run(["git", "-C", str(root), "status", "--porcelain"], capture_output=True, text=True)
    if git.returncode or git.stdout.strip():
        raise SystemExit("Refusing to run: the git tree is not clean, so the design is not frozen.\n"
                         + (git.stdout or git.stderr))
    return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def _clean(value):
    """NaN -> None, so the report is valid JSON."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return None if isinstance(value, float) and not np.isfinite(value) else value


def _blind(data):
    """A copy of `data` in which no review after the development period has a label."""
    index = data.index.copy()
    index.loc[index["date"] > DEV_END, "filtered"] = False
    return Data(index, data.sample_ids)


def evaluate(data, models, n=1000):
    blind = _blind(data)
    cutoffs, splits = {}, {}
    for split in data.final_splits():
        y = data.labels(split.test).to_numpy()
        users = data.index.loc[split.test, "user_id"].to_numpy()
        scores, flags, out = {}, {}, {}
        for name, factory in models.items():
            model = factory().fit(blind, split)
            scores[name] = np.asarray(model.score(blind, split.test), dtype=float)
            if not np.isfinite(scores[name]).all() or len(scores[name]) != len(y):
                raise ValueError(f"{name} did not return one finite score per review")
            if hasattr(model, "cutoff"):
                cutoffs[name] = None if model.cutoff is None else float(model.cutoff)
            elif name not in cutoffs:
                cutoffs[name] = development_cutoff(factory, blind)
            cut = np.inf if cutoffs[name] is None else cutoffs[name]
            flags[name] = (scores[name] >= cut).astype(float)
            intervals = {m: bootstrap_interval(y, scores[name], users, f, n)[1:] for m, f in RANK.items()}
            intervals |= {m: bootstrap_interval(y, flags[name], users, f, n)[1:] for m, f in AT_CUTOFF.items()}
            out[name] = {"cutoff": cutoffs[name], **summary(y, scores[name], cutoffs[name]), "interval95": intervals}
        paired = {}
        for other in models:
            if other == MAIN or MAIN not in models:
                continue
            pairs = {m: paired_bootstrap(y, scores[MAIN], scores[other], users, f, n) for m, f in RANK.items()}
            pairs |= {m: paired_bootstrap(y, flags[MAIN], flags[other], users, f, n) for m, f in AT_CUTOFF.items()}
            paired[f"{MAIN} minus {other}"] = {m: {"difference": d, "low": lo, "high": hi}
                                               for m, (d, lo, hi) in pairs.items()}
        splits[split.name] = {"n": len(y), "reviewers": int(len(set(users))), "filtered_share": float(y.mean()),
                              "flag_nothing_accuracy": float(1 - y.mean()), "models": out, "paired": paired}
    return splits


def main(data=None, models=None, root=ROOT, n=1000):
    report = Path(root) / REPORT
    commit = _refuse_if_unsafe(root, report)
    result = _clean({"commit": commit, "accuracy_floor": FLOOR, "bootstrap_resamples": n, "notes": NOTES,
                     "splits": evaluate(data or Data.load(), models or default_models(), n)})
    text = json.dumps(result, indent=2, allow_nan=False)
    report.parent.mkdir(parents=True, exist_ok=True)
    with open(report, "x") as f:  # never overwrite
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
