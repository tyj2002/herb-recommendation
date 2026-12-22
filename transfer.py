"""Compare prescription de-duplication and unsupervised mixture adaptation against entry 10."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from recommend import (encode, kernel, load_dataset, marginal_model, marginal_scores, np,
                       projection, ranked, solve_kernel, unit_rows)
from variants import latent_symptoms, similarities
from latent_rank import fit_logistic


def partition(ids, labels, fold):
    if fold == "random":
        rng = np.random.default_rng(2026)
        q = np.sort(rng.permutation(ids)[: len(ids)//8])
    elif fold.startswith("block"):
        q = np.array_split(ids, 5)[int(fold[-1])]
    elif fold.startswith("recipe"):
        groups = sorted({tuple(sorted(labels[i])) for i in ids})
        rng = np.random.default_rng(1210 + int(fold[-1]))
        sel = {groups[j] for j in rng.permutation(len(groups))[:len(groups)//5]}
        q = np.array([i for i in ids if tuple(sorted(labels[i])) in sel])
    else:
        raise ValueError(fold)
    return np.setdiff1d(ids, q), q


def membership(matrix, k):
    rng = np.random.default_rng(1210)
    centers = matrix[rng.choice(len(matrix), k, replace=False)]
    for _ in range(14):
        assignment = (matrix @ centers.T).argmax(axis=1)
        centers = np.zeros_like(centers)
        np.add.at(centers, assignment, matrix)
        centers = unit_rows(centers)
    return (matrix @ centers.T).argmax(axis=1)


def symptom_events(x):
    binary, first = x
    size = binary.sum(axis=1, keepdims=True)
    single = (size == 1).astype(np.float32)
    # A categorical event distribution per record, distinguishing single and multiple symptoms.
    return np.concatenate([single * binary, (1 - single) * binary / size], axis=1)


def infer_ratio(group, observed, target):
    k = int(group.max()) + 1
    counts = np.bincount(group, minlength=k)
    distribution = np.zeros((k, observed.shape[1]), dtype=np.float32)
    np.add.at(distribution, group, observed)
    prior = counts / len(group)
    base = (observed.sum(axis=0) + 0.01) / (len(group) + 0.01*observed.shape[1])
    distribution = (distribution + 25 * base) / (counts[:, None] + 25)
    wanted = target.mean(axis=0)
    weights = prior.copy()
    for _ in range(100):
        expected = (weights @ distribution).clip(1e-12)
        updated = weights * (distribution @ (wanted / expected))
        weights = 0.975 * updated + 0.025 * prior
    return np.clip(weights[group] / prior[group], 0.20, 5.0).astype(np.float32)


def prepare(ids, q, features, labels, names, n_items, adapt):
    records = [features[u] for u in ids]
    x, first = encode(records, len(names))
    query = encode([features[u] for u in q], len(names))
    truth = np.zeros((len(ids), n_items), dtype=np.float32)
    recipes = []
    for i,u in enumerate(ids):
        items = labels[u]
        truth[i, items] = 1
        recipes.append(tuple(sorted(items)))
    freq = Counter(recipes)
    repeats = np.array([freq[t] for t in recipes], dtype=np.float32)
    # Only prescription labels from the fitting fold determine the latent groups.
    weights = {
        "old": np.ones(len(ids), dtype=np.float32),
        "unique": repeats ** -0.65,
    }
    if adapt:
        herb_profiles = unit_rows(truth * np.log1p(len(truth) / (truth.sum(axis=0) + 1)) ** 0.5)
        observed, target = symptom_events((x,first)), symptom_events(query)
        ratios = [infer_ratio(membership(herb_profiles,k),observed,target) for k in (24,64)]
        rx_ratio = np.sqrt(ratios[0] * ratios[1])
        source_ratio = infer_ratio(np.asarray(ids) // 256, observed, target)
        weights.update(rx_mix=rx_ratio, source_mix=source_ratio,
                       combined=(rx_ratio * source_ratio) ** 0.5 / repeats ** 0.35)
    keys = {}
    index = np.array([keys.setdefault((s[0], *sorted(s[1:])),len(keys)) for s in records])
    grouped, groupfirst = encode(list(keys), len(names))
    truth *= 10 / (5 + truth.sum(axis=1, keepdims=True))
    return grouped, groupfirst, index, truth, query, weights


def models(ids, query_ids, features, labels, names, n_items, neural=False):
    x, first, index, truth, (q, qfirst), weights = prepare(ids, query_ids, features, labels, names, n_items, not neural)
    reference = projection(x, first, names)
    gram = kernel(reference, reference)
    cross = kernel(projection(q, qfirst, names), reference)
    result = {}
    for model, weight in weights.items():
        weight = weight / weight.mean()
        counts = np.bincount(index, weights=weight).astype(np.float32)
        totals = np.zeros((len(x), n_items), dtype=np.float32)
        np.add.at(totals, index, truth * weight[:, None])
        rates, prior = marginal_model(x, counts, totals, names)
        marginal = marginal_scores(q, qfirst, rates, prior)
        regression = cross @ solve_kernel(gram, counts, totals, ridge=0.2)
        profiles = latent_symptoms(x, counts, totals, prior, names)
        local = np.empty_like(marginal)
        for begin in range(0, len(q), 256):
            end = begin + 256
            sim = similarities(x, first, q[begin:end], qfirst[begin:end], counts, names, profiles) ** 14
            local[begin:end] = (sim @ totals + marginal[begin:end]) / ((sim @ counts)[:, None] + 1)
        result[model] = 0.25 * marginal + 0.25 * regression + 0.50 * local
    if neural:
        epochs = fit_logistic(x, first, q, qfirst, names, index, truth)
        for epoch, scores in epochs.items():
            result[f"logit{epoch}"] = scores
            result[f"blend{epoch}"] = 0.4*scores + 0.3*result["unique"] + 0.3*result["old"]
    return result


def scores_by_row(predictions, ids, labels):
    return np.array([2*len(set(p).intersection(labels[u]))/(5+len(labels[u])) for p,u in zip(predictions,ids)])


def save_entry(path, ids, predictions):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["user_id","item_ids"])
        for u,p in zip(ids, predictions):
            writer.writerow([u,json.dumps(p.tolist(), separators=(",",":"))])


def run(root, output, folds, chosen, neural):
    features, labels, test, n_items, names = load_dataset(root)
    all_ids = np.array(sorted(labels))
    output.mkdir(parents=True, exist_ok=True)
    for fold in folds:
        if fold == "test":
            train, query = all_ids, [int(r["user_id"]) for r in test]
        else:
            train, query = partition(all_ids, labels, fold)
        result = models(train, query, features, labels, names, n_items, neural)
        ranks = {key: ranked(value) for key,value in result.items()}
        if fold == "test":
            for key in chosen:
                save_entry(output / (key + ".csv"), query, ranks[key])
            continue
        values = {k:scores_by_row(p, query, labels) for k,p in ranks.items()}
        summary = {k:round(float(v.mean()),6) for k,v in values.items()}
        print(fold,len(query),json.dumps(summary),flush=True)
        (output/(fold+".json")).write_text(json.dumps(summary,indent=2),encoding="utf-8")
        np.savez_compressed(output/(fold+"_scores.npz"), ids=query, **values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--folds", nargs="+", required=True)
    parser.add_argument("--entries", nargs="*",default=[])
    parser.add_argument("--neural", action="store_true")
    args = parser.parse_args()
    run(args.data_root,args.output,args.folds,args.entries,args.neural)
