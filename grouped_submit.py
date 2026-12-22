"""Run the grouped models on official data or a labeled validation split."""
import argparse
from pathlib import Path

from refine import components, load_dataset, np, ranked, save_entry, scores_by_row, split
from bag_rank import bagged


# Each tuple controls prescription shift, length shift, neural encoder weight,
# duplicate discount and resampled low-rank weight, respectively.
# Groups are single symptoms, previously seen combinations, unseen combinations.
BALANCED = (.60, .45, .15, .14, .20)
CONFIGS = {
    "19_smooth": ((.40,.45,.50,.14,.40), (.40,.45,.15,.14,.20), BALANCED),
    "20_transfer": ((.60,.45,.50,.06,.40), (.60,.45,.15,.06,.20), (1.,.45,0,.06,.20)),
    "21_blend": ((.80,.45,.50,.14,.40), BALANCED, BALANCED),
    "22_length": ((.80,.75,.50,.14,.40), (.40,.75,.15,.14,.20), (.60,.75,.15,.14,.40)),
    "23_adapt": ((.80,.75,.50,.06,.20), BALANCED, (.80,.75,.15,.14,.40)),
}


def calc(c, parameters):
    shift, length, net, dedup, votes = parameters
    low_rank = .40 - votes
    score = .30 * (c["raw"] + c["unique"]) + low_rank*c["logistic"] + votes*c["votes"]
    score = (1-net)*score + net*c["neural"] + dedup*(c["unique"]-c["raw"])
    return score * np.exp(shift*c["shift"] + length*c["length"])


def run(root, folder, fold, cache=None):
    features, labels, test, items, names = load_dataset(root)
    train, query = split(fold, features, labels, test, names)
    _, first, inverse = np.unique([str(features[u]) for u in query],
                                  return_index=True, return_inverse=True)
    unique = query[first]
    if cache:
        values = {}
        for directory in cache:
            with np.load(directory / (fold+".npz")) as saved:
                assert np.array_equal(first,saved["first"])
                if "query" in saved:
                    assert np.array_equal(query,saved["query"])
                for k in saved.files:
                    if k in ("shift","length","raw","unique","logistic","neural","votes"):
                        values[k] = saved[k]
    else:
        full = components(train,query,features,labels,items,names)
        values = {k: v[first] for k,v in full.items()}
        values["votes"] = bagged(train, unique, features, labels, items, names)
    single = np.array([len(features[u])==1 for u in unique])
    patterns = {tuple(sorted(features[u])) for u in train}
    known = np.array([tuple(sorted(features[u])) in patterns for u in unique])
    group = np.where(single,0,np.where(known,1,2))
    out = {}
    for name, config in CONFIGS.items():
        parameters = np.array(config,dtype=np.float32)[group]
        scores = calc(values,np.split(parameters,5,axis=1))
        predictions = ranked(scores)[inverse]
        if fold=="test":
            folder.mkdir(parents=True,exist_ok=True)
            save_entry(folder/(name+".csv"), query, predictions)
        else:
            out[name] = float(scores_by_row(predictions,query,labels).mean())
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=Path("submissions"))
    parser.add_argument("--folds",nargs="+",default=["test"])
    args=parser.parse_args()
    for fold in args.folds:
        result = run(args.data_root,args.output,fold)
        print(fold, result, flush=True)
