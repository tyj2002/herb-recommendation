"""Ensemble symptom encoders with regularized local training frequencies."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS","3")
from recommend import np, load_dataset, ranked
from latent_rank import design, logits_to_prob
from transfer import models, prepare, partition, save_entry, scores_by_row


def balance(ids, first, positive, width):
    # Estimate corpus-specific herb rates and concentration of the presenting symptom.
    block = ids // width
    n_blocks = int(block.max()) + 1
    n_symptoms = int(first.max()) + 1
    size = np.bincount(block,minlength=n_blocks)
    local = np.zeros((n_blocks,positive.shape[1]),np.float32)
    np.add.at(local,block,positive)
    prior = (positive.sum(axis=0)+1)/(len(ids)+2)
    ratio = ((size[:,None]+80)*prior/(local+80*prior))**0.55
    concentration = np.bincount(block*n_symptoms+first,minlength=n_blocks*n_symptoms).reshape(n_blocks,n_symptoms)
    expected = size[:,None]*concentration.sum(axis=0)/len(ids)
    case = np.sqrt((3+expected[block,first])/(3+concentration[block,first]))
    return np.clip(case,0.35,1.8).astype(np.float32),np.clip(ratio[block],0.4,1.8).astype(np.float32)


def network(train,q,features,labels,names,n_items,plain_only=False):
    x,first,idx,target,(y,yfirst),_ = prepare(train,q,features,labels,names,n_items,False)
    a,b = design(x,first,names),design(y,yfirst,names)
    pos = (target>0).astype(np.float32)
    signals={}
    for seed,width,kind in [(83,96,"plain"),(127,128,"balanced"),(311,512,"balanced")]:
        if plain_only and kind!="plain":
            continue
        rng=np.random.default_rng(seed)
        case,correction=balance(train,first[idx],pos,width)
        z=.5*target
        if kind=="balanced":
            # Keep each herb's aggregate training mass while reducing source-specific spikes.
            z=z*correction
            z*=((target.sum(axis=0)*.5+.01)/((z*case[:,None]).sum(axis=0)+.01))
        else:
            case.fill(1)
        z=np.clip(z,0,.98)
        hidden=128
        enc=rng.normal(0,.075,(a.shape[1],hidden)).astype(np.float32)
        out=rng.normal(0,.06,(hidden,n_items)).astype(np.float32)
        bias=np.log((z.sum(axis=0)+.2)/(len(z)-z.sum(axis=0)+.2))
        params=[enc,out,bias]
        mu=[np.zeros_like(p) for p in params]
        var=[np.zeros_like(p) for p in params]
        step=0
        snapshots=[]
        for epoch in range(1,19):
            order=rng.permutation(len(idx))
            for i in range(0,len(order),384):
                rows=order[i:i+384]
                batch=a[idx[rows]]
                representation=np.tanh(batch@enc)
                mask=(rng.random(representation.shape,dtype=np.float32)>.18)/np.float32(.82)
                dropped=representation*mask
                error=(logits_to_prob(dropped@out+bias)-z[rows])*(case[rows,None]/len(rows))
                grads=[batch.T@((error@out.T)*mask*(1-representation**2)), dropped.T@error,error.sum(axis=0)]
                step+=1
                alpha=.0028*np.sqrt(1-.999**step)/(1-.9**step)
                for p,g,m,v in zip(params,grads,mu,var):
                    m*=.9
                    m+=.1*g
                    v*=.999
                    v+=.001*g*g
                    p-=alpha*m/(np.sqrt(v)+1e-8)
            if epoch in (7,12,18):
                snapshots.append(2*logits_to_prob(np.tanh(b@enc)@out+bias))
        signals.setdefault(kind,[]).append(np.mean(snapshots,axis=0))
    return {k:np.mean(parts,axis=0) for k,parts in signals.items()}


def run(root,folder,folds):
    features, labels, test, n_items, names=load_dataset(root)
    ids=np.array(sorted(labels))
    folder.mkdir(parents=True,exist_ok=True)
    for fold in folds:
        train,q=(ids,[int(r["user_id"]) for r in test]) if fold=="test" else partition(ids,labels,fold)
        base=models(train,q,features,labels,names,n_items,neural=True)["blend8"]
        nets=network(train,q,features,labels,names,n_items)
        scores={"entry11":base}
        for key,mat in nets.items():
            for w in (.35,.65):
                scores[f"{key}{w}"]=(1-w)*base+w*mat
        scores["mixed"]=.45*base+.20*nets["plain"]+.35*nets["balanced"]
        if fold=="test":
            for name,mat in scores.items():
                save_entry(folder/(name+".csv"),q,ranked(mat))
        else:
            vals={k:scores_by_row(ranked(m),q,labels) for k,m in scores.items()}
            print(fold,{k:round(float(v.mean()),6) for k,v in vals.items()},flush=True)
            np.savez_compressed(folder/(fold+".npz"),ids=q,**vals)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--folds",nargs="+",required=True)
    a=p.parse_args()
    run(a.data_root,a.output,a.folds)
