"""Train the symptom encoder and apply a partial correction for prescription-length shift."""
import argparse
import os
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS","3")
from recommend import encode, load_dataset, np, ranked
from transfer import partition, models, symptom_events, save_entry, scores_by_row
from source_rank import network
from length_shift import adjust


def target_like(ids,features,test,names):
    # Hold out whole training blocks whose symptom mix most resembles the official test set.
    train_events=symptom_events(encode([features[u] for u in ids],len(names)))
    test_events=symptom_events(encode([features[int(r["user_id"])] for r in test],len(names)))
    log_ratio=np.log((test_events.mean(axis=0)+.0005)/(train_events.mean(axis=0)+.0005))
    block_ids=ids//128
    per_case=train_events@log_ratio
    avg=np.bincount(block_ids,weights=per_case)/np.bincount(block_ids)
    chosen=np.argsort(-avg,kind="stable")[:round(len(avg)*.20)]
    selected=np.isin(block_ids,chosen)
    return ids[~selected],ids[selected]


def run(root,folder,folds):
    features,labels,test,n_items,names=load_dataset(root)
    ids=np.array(sorted(labels))
    folder.mkdir(parents=True,exist_ok=True)
    for fold in folds:
        if fold=="test":
            train,q=ids,[int(r["user_id"]) for r in test]
        elif fold=="target_like":
            train,q=target_like(ids,features,test,names)
        else:
            train,q=partition(ids,labels,fold)
        old=models(train,q,features,labels,names,n_items,neural=True)["blend8"]
        net=network(train,q,features,labels,names,n_items,plain_only=True)["plain"]
        ensemble=.65*old+.35*net
        partial=adjust(ensemble,train,q,features,labels,names,n_items)["length0.4"]
        if fold=="test":
            save_entry(folder/"12_calibrated.csv",q,ranked(partial))
            save_entry(folder/"encoder.csv",q,ranked(ensemble))
            save_entry(folder/"entry11.csv",q,ranked(old))
        else:
            values={k:scores_by_row(ranked(v),q,labels) for k,v in
                    {"old":old,"encoder":ensemble,"partial":partial}.items()}
            print(fold,len(q),{k:round(float(v.mean()),6) for k,v in values.items()},flush=True)
            np.savez_compressed(folder/(fold+".npz"),ids=q,**values)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--folds",nargs="+",default=["test"])
    a=p.parse_args()
    run(a.data_root,a.output,a.folds)
