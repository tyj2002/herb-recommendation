"""Calibrate the mixture of training prescriptions against unlabeled target symptoms."""
import argparse
import os
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS","3")
from reverse_rank import reverse_likelihood
from recommend import np, load_dataset, encode, ranked
from transfer import models, partition, scores_by_row, save_entry, symptom_events


def factors(train,q,features,labels,n_items,names):
    drugs,counts,symptoms,lengths=reverse_likelihood(train,features,labels,n_items,names)
    x,first=encode([features[u] for u in train],len(names))
    y,yfirst=encode([features[u] for u in q],len(names))
    true_train=symptom_events((x,first)).mean(axis=0)
    target=symptom_events((y,yfirst)).mean(axis=0)
    likelihood=np.concatenate([lengths[:,0:1]*symptoms,(1-lengths[:,0:1])*symptoms],axis=1)
    prior=counts/counts.sum()
    expected=prior@likelihood
    # Match changes relative to training prevalence; shrink rare symptom counts.
    change=(target+4/len(q))/(true_train+4/len(q))
    wanted=expected*np.clip(change,.2,5.)
    wanted/=wanted.sum()
    mix=prior.copy()
    for _ in range(45):
        ratio=wanted/np.maximum(mix@likelihood,1e-10)
        mix=.95*mix*(likelihood@ratio)+.05*prior
    shift=np.clip(mix/prior,.35,3.)
    key={}
    idx=[key.setdefault(tuple(sorted(labels[u])),len(key)) for u in train]
    truth=drugs[idx]
    truth*=10/(5+truth.sum(axis=1,keepdims=True))
    weights=shift[idx]
    pooled=(weights@truth+1)/(truth.sum(axis=0)+1)
    x[np.arange(len(x)),first]+=.5
    y[np.arange(len(y)),yfirst]+=.5
    cond=(x.T@(weights[:,None]*truth)+20*pooled)/(x.T@truth+20)
    return (y@np.log(cond))/y.sum(axis=1,keepdims=True)


def run(root,out,folds):
    features,labels,test,n_items,names=load_dataset(root)
    ids=np.array(sorted(labels))
    out.mkdir(parents=True,exist_ok=True)
    for fold in folds:
        if fold=="test":
            train,q=ids,[int(r["user_id"]) for r in test]
        elif fold=="target_like":
            from entry12 import target_like
            train,q=target_like(ids,features,test,names)
        else:
            train,q=partition(ids,labels,fold.replace("stress","block"))
            if fold.startswith("stress"):
                prob=np.clip(np.array([len(labels[u]) for u in q])/15,.12,1)
                q=q[np.random.default_rng(105).random(len(q))<prob]
        base=models(train,q,features,labels,names,n_items,neural=True)["blend8"]
        shift=factors(train,q,features,labels,n_items,names)
        candidates={"entry11":base,**{f"shift{w}":base*np.exp(w*shift) for w in (.35,.65,1.0)}}
        if fold=="test":
            for k,v in candidates.items():
                save_entry(out/(k+".csv"),q,ranked(v))
        else:
            vals={k:scores_by_row(ranked(v),q,labels) for k,v in candidates.items()}
            print(fold,{k:round(float(v.mean()),6) for k,v in vals.items()},flush=True)
            np.savez_compressed(out/(fold+".npz"),ids=q,**vals)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--folds",nargs="+",required=True)
    a=p.parse_args()
    run(a.data_root,a.output,a.folds)
