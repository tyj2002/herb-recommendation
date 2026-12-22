"""Generate fold-specific score components for the final top-five ranker."""
import argparse
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "3"
from entry12 import target_like
from length_shift import adjust
from mixture_rank import factors
from recommend import load_dataset, np, ranked
from source_rank import network
from transfer import models, partition, save_entry, scores_by_row


def split(fold, features, labels, test, names):
    ids = np.array(sorted(labels))
    if fold == "test":
        return ids, np.array([int(row["user_id"]) for row in test])
    if fold == "target_like":
        return target_like(ids, features, test, names)
    if fold.startswith("check"):
        rng = np.random.default_rng(int(fold[5:]))
        blocks = ids // 96
        unique = np.unique(blocks)
        held = rng.choice(unique, size=round(.2 * len(unique)), replace=False)
        mask = np.isin(blocks, held)
        return ids[~mask], ids[mask]
    return partition(ids, labels, fold)


def components(train, query, features, labels, n_items, names):
    output = models(train, query, features, labels, names, n_items, neural=True)
    base = output["blend8"]
    shift = factors(train, query, features, labels, n_items, names)
    length = adjust(np.ones_like(base), train, query, features, labels, names, n_items)
    encoder = network(train, query, features, labels, names, n_items, plain_only=True)
    return dict(base=base, shift=shift, length=np.log(length["length1.0"]),
                neural=encoder["plain"], logistic=output["logit8"],
                unique=output["unique"], raw=output["old"])


def cache_fold(root, cache, fold):
    features, labels, test, n_items, names = load_dataset(root)
    train, query = split(fold, features, labels, test, names)
    _, first, inverse = np.unique([str(features[u]) for u in query],
                                  return_index=True, return_inverse=True)
    values = components(train, query, features, labels, n_items, names)
    ref = ranked(values["base"] * np.exp(.65 * values["shift"]))
    if fold != "test":
        print(fold, scores_by_row(ref, query, labels).mean(), flush=True)
    cache.mkdir(exist_ok=True, parents=True)
    np.savez(cache / fold, query=query, inverse=inverse, first=first,
             **{key: value[first] for key, value in values.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", required=True)
    args = parser.parse_args()
    for name in args.folds:
        cache_fold(args.data_root, args.cache, name)
