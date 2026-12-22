"""Average low-rank herb scores over training trajectories and resampled source blocks."""
import argparse
import os
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS","3")
from latent_rank import design, logits_to_prob
from recommend import np, ranked, load_dataset
from transfer import models, prepare, partition, scores_by_row, save_entry
from entry12 import target_like
from length_shift import adjust


def bagged(train,q,features,labels,n_items,names):
    x,first,idx,truth,(y,yfirst),_=prepare(train,q,features,labels,names,n_items,False)
    a,b=design(x,first,names),design(y,yfirst,names)
    pos=(truth>0).astype(np.float32)
    pos/=np.sqrt(pos.sum(axis=1,keepdims=True))
    pos/=np.sqrt((pos**2).sum(axis=0)+3)
    eig,vec=np.linalg.eigh(pos.T@pos)
    truth*=.5
    votes=[]
    blocks=train//128
    for seed,rank in [(182,48),(381,80),(617,120)]:
        rng=np.random.default_rng(seed)
        drug=(vec[:,-rank:]*np.sqrt(eig[-rank:])*1.8).T.copy()
        enc=rng.normal(0,.023,(a.shape[1],rank)).astype(np.float32)
        bias=np.log((truth.sum(axis=0)+.1)/(len(truth)-truth.sum(axis=0)+.1))
        params=[enc,drug,bias]
        mu=[np.zeros_like(p) for p in params]
        var=[np.zeros_like(p) for p in params]
        selected=rng.random(blocks.max()+1)>.12
        usable=np.where(selected[blocks])[0]
        step=0
        for epoch in range(1,15):
            order=rng.permutation(usable)
            for i in range(0,len(order),384):
                rows=order[i:i+384]
                batch=a[idx[rows]]
                hidden=batch@enc
                err=(logits_to_prob(hidden@drug+bias)-truth[rows])/len(rows)
                grads=[batch.T@(err@drug.T),hidden.T@err,err.sum(axis=0)]
                step+=1
                rate=.003*np.sqrt(1-.999**step)/(1-.9**step)
                for p,g,m,v in zip(params,grads,mu,var):
                    m*=.9
                    m+=.1*g
                    v*=.999
                    v+=.001*g*g
                    p-=rate*m/(np.sqrt(v)+1e-8)
            if epoch in (6,8,10,12,14):
                votes.append(2*logits_to_prob((b@enc)@drug+bias))
    return np.mean(votes,axis=0)


def run(root,out,folds):
    features,labels,test,n_items,names=load_dataset(root)
    ids=np.array(sorted(labels))
    out.mkdir(parents=True,exist_ok=True)
    for fold in folds:
        if fold=="test": train,q=ids,[int(r["user_id"]) for r in test]
        elif fold=="target_like": train,q=target_like(ids,features,test,names)
        else: train,q=partition(ids,labels,fold)
        fit=models(train,q,features,labels,names,n_items,neural=True)
        old=fit["blend8"]
        votes=bagged(train,q,features,labels,n_items,names)
        new=.25*(fit["old"]+fit["unique"])+.1*fit["logit8"]+.4*votes
        calibrated=adjust(new,train,q,features,labels,names,n_items)["length0.4"]
        pred={"entry11":old,"bag":new,"calibrated":calibrated}
        if fold=="test":
            for k,v in pred.items():save_entry(out/(k+".csv"),q,ranked(v))
        else:
            vals={k:scores_by_row(ranked(v),q,labels) for k,v in pred.items()}
            print(fold,{k:round(float(v.mean()),6) for k,v in vals.items()},flush=True)
            np.savez_compressed(out/(fold+".npz"),ids=q,**vals)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--folds",nargs="+",default=["test"])
    a=p.parse_args()
    run(a.data_root,a.output,a.folds)
