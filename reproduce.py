"""Recreate the submitted file or run the comparisons reported in Table 1."""
import argparse
from pathlib import Path

from grouped_submit import CONFIGS, calc
from refine import components, load_dataset, np, ranked, save_entry, scores_by_row, split
from bag_rank import bagged


def run(root, fold, output):
    features, labels, test, n_items, names = load_dataset(root)
    train, query = split(fold, features, labels, test, names)
    _, first, inverse = np.unique([str(features[u]) for u in query],
                                  return_index=True, return_inverse=True)
    unique = query[first]
    full = components(train, query, features, labels, n_items, names)
    inputs = {name: value[first] for name, value in full.items()}
    inputs["votes"] = bagged(train, unique, features, labels, n_items, names)
    multi = np.array([len(features[u]) > 1 for u in unique], dtype=np.int32)
    config = np.array(CONFIGS["21_blend"], dtype=np.float32)
    grouped = config[multi]
    unadjusted = grouped.copy()
    unadjusted[:, :2] = 0
    comparisons = {
        "uniform_single": config[np.zeros_like(multi)],
        "uniform_multiple": config[np.ones_like(multi)],
        "grouped_uncalibrated": unadjusted,
        "grouped_calibrated": grouped,
    }
    for name, parameters in comparisons.items():
        if fold == "test" and name != "grouped_calibrated":
            continue
        scores = calc(inputs, np.split(parameters, 5, axis=1))
        recommendations = ranked(scores)[inverse]
        if fold == "test":
            output.parent.mkdir(exist_ok=True, parents=True)
            save_entry(output, query, recommendations)
            print(output, len(query))
        else:
            metric = scores_by_row(recommendations, query, labels)
            print(f"{fold} {name} F1@5={metric.mean():.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--fold", default="test",
                        choices=["test","block0","block1","block2","block3","block4",
                                 "recipe0","recipe1","target_like","check178","check920","check360"])
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    args = parser.parse_args()
    run(args.data_root, args.fold, args.output)
