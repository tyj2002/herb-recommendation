"""Train a symptom-set kernel model or rank herbs with saved coefficients."""
import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np

RIDGE = 0.2
MARGINAL_FRACTION = 0.5


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_dataset(root):
    directory = root / "data"
    features = {int(r["user_id"]): tuple(json.loads(r["symptom_ids"]))
                for r in rows(directory / "user_features.csv")}
    labels = {}
    for row in rows(directory / "train_interactions.csv"):
        labels.setdefault(int(row["user_id"]), []).append(int(row["item_id"]))
    test = rows(directory / "test.csv")
    assert set(labels).isdisjoint(int(r["user_id"]) for r in test)
    items = sorted(int(r["item_id"]) for r in rows(directory / "items.csv"))
    assert items == list(range(len(items)))
    with np.load(root / "features" / "symptom_bge.npz") as vectors:
        assert np.array_equal(vectors["symptom_ids"], np.arange(len(vectors["vectors"])))
        names = vectors["vectors"].copy()
    names -= names.mean(axis=0)
    names /= np.maximum(np.linalg.norm(names, axis=1, keepdims=True), 1e-9)
    return features, labels, test, len(items), names


def encode(records, n_symptoms):
    # Retain the first position as a feature, while the main representation is a set.
    binary = np.zeros((len(records), n_symptoms), dtype=np.float32)
    for row, symptoms in enumerate(records):
        binary[row, list(symptoms)] = 1
    first = np.array([s[0] for s in records])
    return binary, first


def group_training(ids, features, labels, n_items, n_symptoms, weighted=True):
    groups = {}
    indices = []
    for uid in ids:
        symptoms = features[uid]
        key = (symptoms[0], *sorted(symptoms[1:]))
        indices.append(groups.setdefault(key, len(groups)))
    counts = np.bincount(indices).astype(np.float32)
    totals = np.zeros((len(groups), n_items), dtype=np.float32)
    for uid, group in zip(ids, indices):
        herbs = labels[uid]
        totals[group, herbs] += 10 / (5 + len(herbs)) if weighted else 1
    binary, first = encode(list(groups), n_symptoms)
    return binary, first, counts, totals


def unit_rows(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9)


def projection(binary, first, names):
    return (unit_rows(binary), unit_rows(binary @ names),
            np.log(binary.sum(axis=1)), first)


def kernel(a, b):
    ids, meaning, size, first = a
    ids_b, meaning_b, size_b, first_b = b
    overlap = np.clip(ids @ ids_b.T, 0, 1)
    semantic = np.clip(meaning @ meaning_b.T, -1, 1)
    length_kernel = np.exp(-np.abs(size[:, None] - size_b))
    first_match = first[:, None] == first_b
    return (0.15 + 0.15 * length_kernel + 0.42 * overlap +
            0.20 * overlap ** 3 + 0.08 * first_match +
            0.18 * semantic + 0.12 * semantic ** 3) * (0.75 + 0.25 * length_kernel)


def solve_kernel(gram, counts, totals, ridge):
    system = gram.copy()
    system.flat[::len(counts) + 1] += ridge / counts
    return np.linalg.solve(system, totals / counts[:, None])


def marginal_model(binary, counts, totals, names):
    occurrences = binary.T @ counts
    positive = binary.T @ totals
    prior = (totals.sum(axis=0) + 0.01) / counts.sum()
    # Borrow evidence from nearby symptom names, chiefly for rare symptoms.
    affinity = np.maximum(names @ names.T, 0) ** 6
    np.fill_diagonal(affinity, 0)
    borrowed = (affinity @ positive + 6 * prior) / (affinity @ occurrences[:, None] + 6)
    marginal = (positive + 12 * borrowed + 8 * prior) / (occurrences[:, None] + 20)
    return marginal, prior


def marginal_scores(binary, first, marginal, prior):
    # Add log-lifts above the herb prior, dampening correlated symptoms.
    weights = binary.copy()
    weights[np.arange(len(first)), first] += 0.25
    log_lift = np.log(marginal / prior)
    log_scores = np.log(prior) + (weights @ log_lift) / (weights.sum(axis=1, keepdims=True) ** 0.65 * 1.25 ** 0.35)
    return np.exp(log_scores)


def fit(ids, features, labels, n_items, names, ridge):
    binary, first, counts, totals = group_training(ids, features, labels, n_items, len(names))
    projected = projection(binary, first, names)
    gram = kernel(projected, projected)
    coef = solve_kernel(gram, counts, totals, ridge)
    marginal, prior = marginal_model(binary, counts, totals, names)
    return dict(binary=binary, first=first, coef=coef, marginal=marginal, prior=prior, names=names)


def combine(regression, marginal, fraction):
    return (1 - fraction) * regression + fraction * marginal


def ranked(scores):
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite prediction")
    return np.argsort(-scores, axis=1, kind="stable")[:, :5]


def write_predictions(model, test, output):
    names = model["names"]
    reference = projection(model["binary"], model["first"], names)
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["user_id", "item_ids"])
        for start in range(0, len(test), 256):
            batch = test[start:start + 256]
            binary, first = encode([json.loads(r["symptom_ids"]) for r in batch], len(names))
            regression = kernel(projection(binary, first, names), reference) @ model["coef"]
            marginal = marginal_scores(binary, first, model["marginal"], model["prior"])
            predictions = ranked(combine(regression, marginal, model["fraction"]))
            for row, item_ids in zip(batch, predictions):
                writer.writerow([row["user_id"], json.dumps(item_ids.tolist(), separators=(",", ":"))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="official release containing data/ and features/")
    parser.add_argument("--model", type=Path, default=Path("model.npz"))
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--predict-only", action="store_true")
    args = parser.parse_args()
    if args.predict_only:
        with np.load(args.model, allow_pickle=False) as model:
            write_predictions(dict(model), rows(args.data_root / "data" / "test.csv"), args.output)
    else:
        features, labels, test, n_items, names = load_dataset(args.data_root)
        model = fit(sorted(labels), features, labels, n_items, names, ridge=RIDGE)
        model["fraction"] = np.float32(MARGINAL_FRACTION)
        np.savez_compressed(args.model, **model)
        write_predictions(model, test, args.output)
