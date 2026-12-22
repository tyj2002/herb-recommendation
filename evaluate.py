"""Compare models on a development split and measure the frozen choice on a holdout."""
import argparse
from pathlib import Path
import json

from recommend import (MARGINAL_FRACTION, RIDGE, combine, encode, group_training, kernel, load_dataset, marginal_model,
                       marginal_scores, np, projection, ranked, solve_kernel)


def split(labels):
    ids = np.array(sorted(labels))
    np.random.default_rng(2026).shuffle(ids)
    n = len(ids) // 8
    return np.sort(ids[2*n:]), np.sort(ids[n:2*n]), np.sort(ids[:n])


def metrics(scores, ids, labels):
    predictions = ranked(scores)
    hits = np.array([len(set(row) & set(labels[uid])) for row, uid in zip(predictions, ids)])
    sizes = np.array([len(labels[uid]) for uid in ids])
    return {"f1": float(np.mean(2 * hits / (5 + sizes))), "hits": float(hits.mean())}


def evaluate(root, phase, ridge, fraction):
    features, labels, _, n_items, names = load_dataset(root)
    train, dev, holdout = split(labels)
    if phase == "holdout":
        train = np.sort(np.concatenate([train, dev]))
        dev = holdout
    binary, first, counts, totals = group_training(train, features, labels, n_items, len(names))
    query, query_first = encode([features[uid] for uid in dev], len(names))
    ref = projection(binary, first, names)
    gram = kernel(ref, ref)
    cross = kernel(projection(query, query_first, names), ref)
    marginal, prior = marginal_model(binary, counts, totals, names)
    pooled = marginal_scores(query, query_first, marginal, prior)
    result = {"phase": phase, "train": len(train), "eval": len(dev), "comparisons": {}}
    comparisons = result["comparisons"]
    comparisons["global_weighted"] = metrics(np.tile(prior, (len(dev), 1)), dev, labels)
    comparisons["marginal"] = metrics(pooled, dev, labels)
    for penalty in ([0.05, 0.2, 0.5, 1, 3, 10, 30] if phase == "dev" else [ridge]):
        prediction = cross @ solve_kernel(gram, counts, totals, penalty)
        for w in ([0, 0.25, 0.5, 0.75] if phase == "dev" else sorted({0, fraction})):
            scores = combine(prediction, pooled, w)
            key = f"ridge={penalty:g},marginal={w:g}"
            comparisons[key] = metrics(scores, dev, labels)
            if phase == "holdout" and w == fraction:
                for band, mask in {"one": query.sum(axis=1) == 1, "multiple": query.sum(axis=1) > 1}.items():
                    comparisons[band] = dict(count=int(mask.sum()), **metrics(scores[mask], dev[mask], labels))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--phase", choices=["dev", "holdout"], required=True)
    parser.add_argument("--ridge", type=float, default=RIDGE)
    parser.add_argument("--fraction", type=float, default=MARGINAL_FRACTION)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.data_root, args.phase, args.ridge, args.fraction), indent=2))
