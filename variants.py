"""Generate progressive competition entries using the official symptom and training files."""
import argparse
import csv
import json
from pathlib import Path

from evaluate import split
from recommend import (encode, group_training, kernel, load_dataset, marginal_model,
                       marginal_scores, np, projection, ranked, solve_kernel, unit_rows)


def latent_symptoms(binary, counts, totals, prior, names):
    # Compare symptom-specific herb profiles after shrinking sparse rows.
    support = binary.T @ counts
    rates = (binary.T @ totals + 16 * prior) / (support[:, None] + 16)
    residual = (rates - prior) / np.sqrt(prior + 0.002)
    confidence = support / (support + 20)
    return np.concatenate([unit_rows(residual) * np.sqrt(confidence[:, None]),
                           names * np.sqrt(1 - confidence[:, None])], axis=1)


def similarities(binary, first, query, query_first, counts, names, profiles):
    # Rarer symptom matches count more. Exact matches keep similarity one.
    idf = np.sqrt(np.log1p(counts.sum() / (1 + binary.T @ counts)))
    overlap = unit_rows(query * idf) @ unit_rows(binary * idf).T
    text = unit_rows(query @ names) @ unit_rows(binary @ names).T
    label = unit_rows(query @ profiles) @ unit_rows(binary @ profiles).T
    same_first = query_first[:, None] == first
    return np.clip(0.64 * overlap + 0.08 * text + 0.23 * label + 0.05 * same_first, 0, 1)


def cluster_centers(names, k):
    # Spherical k-means on the supplied vocabulary embeddings. Farthest-first initialization.
    centers = [names[0]]
    for _ in range(1, k):
        similarity = names @ np.stack(centers).T
        centers.append(names[np.argmin(similarity.max(axis=1))])
    centers = np.stack(centers)
    for _ in range(40):
        assignments = np.argmax(names @ centers.T, axis=1)
        updated = centers.copy()
        for i in range(k):
            members = names[assignments == i]
            if len(members):
                updated[i] = members.mean(axis=0)
        updated = unit_rows(updated)
        if np.allclose(centers, updated):
            break
        centers = updated
    return centers


def group_rates(groups, counts, totals, n_groups, prior):
    mass = np.bincount(groups, weights=counts, minlength=n_groups)
    herbs = np.zeros((n_groups, totals.shape[1]), dtype=np.float32)
    np.add.at(herbs, groups, totals)
    return (herbs + 8 * prior) / (mass[:, None] + 8)


def predict(train_ids, query_ids, features, labels, names, n_items):
    binary, first, counts, totals = group_training(train_ids, features, labels, n_items, len(names))
    _, _, _, raw = group_training(train_ids, features, labels, n_items, len(names), weighted=False)
    query, query_first = encode([features[uid] for uid in query_ids], len(names))
    prior_raw = raw.sum(axis=0) / counts.sum()
    simple = (binary.T @ raw + 8 * prior_raw) / ((binary.T @ counts)[:, None] + 8)
    marginal, prior = marginal_model(binary, counts, totals, names)
    profiles = latent_symptoms(binary, counts, totals, prior, names)
    ref = projection(binary, first, names)
    coef = solve_kernel(kernel(ref, ref), counts, totals, ridge=0.2)
    clusters = {}
    for k in (8, 16, 32, 48):
        centers = cluster_centers(names, k)
        group = np.argmax(ref[1] @ centers.T, axis=1)
        clusters[k] = (centers, group_rates(group, counts, totals, k, prior))
    predictions = {}
    for start in range(0, len(query_ids), 256):
        x, f = query[start:start+256], query_first[start:start+256]
        rates = marginal_scores(x, f, marginal, prior)
        regression = kernel(projection(x, f, names), ref) @ coef
        previous = 0.5 * (rates + regression)
        sim = similarities(binary, first, x, f, counts, names, profiles)
        weights = sim ** 14
        local = (weights @ totals + rates) / ((weights @ counts)[:, None] + 1)
        blend = 0.50 * previous + 0.50 * local
        batch = {
            "popular": np.broadcast_to(prior_raw, (len(x), n_items)),
            "frequency": x @ simple,
            "weighted": rates,
            "kernel": regression,
            "previous": previous,
            "local": local,
            "blend": blend,
        }
        text = unit_rows(x @ names)
        for k, (centers, by_cluster) in clusters.items():
            batch[f"cluster{k}"] = by_cluster[np.argmax(text @ centers.T, axis=1)]
        for name, scores in batch.items():
            predictions.setdefault(name, []).append(ranked(scores))
    return {name: np.vstack(parts) for name, parts in predictions.items()}


def evaluate(ranks, ids, labels):
    scores = [2 * len(set(picks).intersection(labels[uid])) / (5 + len(labels[uid]))
              for picks, uid in zip(ranks, ids)]
    return float(np.mean(scores))


def generate(root, phase, output, exports):
    features, labels, test, n_items, names = load_dataset(root)
    train, dev, holdout = split(labels)
    if phase == "dev":
        query = dev
    elif phase == "holdout":
        train, query = np.sort(np.concatenate([train, dev])), holdout
    else:
        train, query = sorted(labels), [int(row["user_id"]) for row in test]
    predictions = predict(train, query, features, labels, names, n_items)
    if phase != "test":
        return {name: evaluate(rank, query, labels) for name, rank in predictions.items()}
    output.mkdir(parents=True, exist_ok=True)
    for name, filename in exports.items():
        with (output / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["user_id", "item_ids"])
            for uid, picks in zip(query, predictions[name]):
                writer.writerow([uid, json.dumps(picks.tolist(), separators=(",", ":"))])
    return {"test_rows": len(query), "files": list(exports.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--phase", choices=["dev", "holdout", "test"], required=True)
    parser.add_argument("--output", type=Path, default=Path("submissions"))
    parser.add_argument("--entries", type=Path, help="JSON mapping model names to output filenames")
    args = parser.parse_args()
    exports = json.loads(args.entries.read_text(encoding="utf-8-sig")) if args.entries else {}
    if args.phase == "test" and not exports:
        parser.error("--entries is required for test prediction")
    print(json.dumps(generate(args.data_root, args.phase, args.output, exports), indent=2))
