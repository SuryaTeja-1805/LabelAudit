"""Reproducible review-budget experiments and an unsaved correction preview."""
from collections import defaultdict

import numpy as np

from engine import ROOT, make_case, ridge, scores
from prepare import embed

BUDGETS = (10, 25, 50)
SEEDS = (41, 83, 127, 169, 211)
SIMILAR = (6, 7, 3, 8, 9, 8, 0, 1, 3, 4)


def budget_lab(parameters):
    with np.load(ROOT / "assets/dataset.npz") as bundle:
        pool = bundle["pool"]
    x, truth = pool[:, :-1], pool[:, -1]
    features = embed(x.astype("float32") / 16, parameters)
    raw = x.astype("float32") / 16
    centers = np.stack([raw[truth == digit].mean(axis=0) for digit in range(10)])
    distances = np.square(raw[:, None] - centers[None]).mean(axis=2)
    own = distances[np.arange(len(x)), truth].copy()
    distances[np.arange(len(x)), truth] = np.inf
    alternative = distances.argmin(axis=1)
    borderline = np.argsort(distances.min(axis=1) - own)[:350]
    scenarios = {}
    for scenario in ("Uniform flips", "Confusable digit flips", "Borderline handwriting"):
        observations = defaultdict(list)
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            candidates = borderline if scenario == "Borderline handwriting" else len(x)
            changed = rng.choice(candidates, 175, replace=False)
            noisy = truth.copy()
            if scenario == "Uniform flips":
                noisy[changed] = (truth[changed] + rng.integers(1, 10, len(changed))) % 10
            elif scenario == "Confusable digit flips":
                noisy[changed] = np.asarray(SIMILAR)[truth[changed]]
            else:
                noisy[changed] = alternative[changed]
            case = make_case(x, noisy, parameters, features=features)
            rankings = {
                "LabelAudit combined": [r["id"] for r in case.rows],
                "Model disagreement": [r["id"] for r in sorted(
                    case.rows, key=lambda r: (-r["margin"], r["id"]))],
                "Random review": rng.permutation(len(x)),
            }
            for method, ranking in rankings.items():
                observations[method].append([
                    int(np.count_nonzero(noisy[ranking[:k]] != truth[ranking[:k]]))
                    for k in BUDGETS])
        scenarios[scenario] = dict(observations)
    return {"budgets": BUDGETS, "seeds": SEEDS, "errors": 175, "scenarios": scenarios}


def preview(case, current, index, proposed):
    """Compare group-held-out predictions against fixed, original noisy labels."""
    mask = np.ones(len(case.y), dtype=bool)
    y = case.y.copy()
    for i, value in current.items():
        if value == "exclude":
            mask[i] = False
        elif type(value) is int:
            y[i] = value
    updated = y.copy()
    updated[index] = proposed
    updated_mask = mask.copy()
    updated_mask[index] = True
    folds = np.empty(len(y), dtype=int)
    for row in case.rows:
        folds[row["id"]] = row["fold"]
    probe = folds != folds[index]
    before, after = [], []
    for fold in np.unique(folds[probe]):
        evaluate = folds == fold
        train = ~evaluate
        before.extend(scores(case.features[evaluate], ridge(case.features[train & mask],
                             y[train & mask])).argmax(axis=1) == case.y[evaluate])
        after.extend(scores(case.features[evaluate], ridge(case.features[train & updated_mask],
                            updated[train & updated_mask])).argmax(axis=1) == case.y[evaluate])
    before, after = np.asarray(before), np.asarray(after)
    return {"rows": len(before), "before": int(before.sum()), "after": int(after.sum()),
            "gained": int(np.count_nonzero(~before & after)),
            "lost": int(np.count_nonzero(before & ~after))}
