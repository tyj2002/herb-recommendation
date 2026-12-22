"""Estimate prescription-length mixture shifts using unlabeled symptom frequencies."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS","3")
from recommend import encode, load_dataset, np, ranked
from transfer import partition, models, symptom_events, infer_ratio, scores_by_row, save_entry


def adjust(base, train, query, features, labels, names, n_items):
    x,first=encode([features[u] for u in train],len(names))
    q,qfirst=encode([features[u] for u in query],len(names))
    sizes=np.array([len(labels[u]) for u in train])
    buckets=np.digitize(sizes,[2,4,7,10,15,21])
    ratio=infer_ratio(buckets,symptom_events((x,first)),symptom_events((q,qfirst)))
    ratio=np.clip(ratio,0.45,3.0)
    truth=np.zeros((len(train),n_items),np.float32)
    for row,u in enumerate(train):
        truth[row,labels[u]]=10/(5+sizes[row])
    # Smooth conditional herb-specific importance ratios towards their pooled ratio.
    x[np.arange(len(train)), first] += 0.5
    q[np.arange(len(query)), qfirst] += 0.5
    pooled=(ratio@truth+1)/(truth.sum(axis=0)+1)
    before=x.T@truth
    after=x.T@(truth*ratio[:,None])
    factor=(after+12*pooled)/(before+12)
    log_factor=(q@np.log(factor))/q.sum(axis=1,keepdims=True)
    return {f"length{power}":base*np.exp(power*log_factor) for power in (.4,.75,1.0)}


def run(root,folder,folds):
    features,labels,test,n_items,names=load_dataset(root)
    ids=np.array(sorted(labels))
    folder.mkdir(parents=True,exist_ok=True)
    for fold in folds:
        if fold=="test":
            train,q=ids,[int(r["user_id"]) for r in test]
        else:
            train,q=partition(ids,labels,fold.replace("stress","block"))
            if fold.startswith("stress"):
                # Predefined sensitivity test: oversample longer prescriptions within an unseen block.
                prob=np.clip(np.array([len(labels[u]) for u in q])/15,.12,1)
                q=q[np.random.default_rng(105).random(len(q))<prob]
        base=models(train,q,features,labels,names,n_items,neural=True)["blend8"]
        preds={"entry11":base,**adjust(base,train,q,features,labels,names,n_items)}
        if fold=="test":
            for k,v in preds.items():
                save_entry(folder/(k+".csv"),q,ranked(v))
        else:
            vals={k:scores_by_row(ranked(v),q,labels) for k,v in preds.items()}
            print(fold,{k:round(float(v.mean()),6) for k,v in vals.items()},flush=True)
            np.savez_compressed(folder/(fold+".npz"),ids=q,**vals)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--folds",nargs="+",required=True)
    a=p.parse_args()
    run(a.data_root,a.output,a.folds)
