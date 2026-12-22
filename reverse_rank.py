"""Rank herbs by marginalizing a learned symptom likelihood over observed prescriptions."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
from recommend import load_dataset, encode, np, ranked, unit_rows
from transfer import partition, models, scores_by_row, save_entry


def softmax(logits):
    a = np.exp(logits - logits.max(axis=1, keepdims=True))
    return a / a.sum(axis=1, keepdims=True)


def reverse_likelihood(train, features, labels, n_items, names):
    records = [features[u] for u in train]
    x, first = encode(records, len(names))
    size = x.sum(axis=1).astype(int)
    recipes = {}
    idx = np.array([recipes.setdefault(tuple(sorted(labels[u])),len(recipes)) for u in train])
    drugs, _ = encode(list(recipes), n_items)
    counts = np.bincount(idx).astype(np.float32)
    drug_size = drugs.sum(axis=1,keepdims=True)
    normalized = unit_rows(drugs)
    predictors = np.concatenate([normalized, 0.25*np.log(drug_size)],axis=1)
    lengths = np.eye(4,dtype=np.float32)[np.minimum(size,4)-1]
    # Distinguish primary symptom from the overall symptom distribution.
    target = x / size[:,None].astype(np.float32)
    target[np.arange(len(x)),first] += 0.3
    target /= 1.3
    total = np.concatenate([target, lengths],axis=1)
    n_symptoms = len(names)
    rng = np.random.default_rng(1900)
    embedding = rng.normal(0,.08,(predictors.shape[1],96)).astype(np.float32)
    output = rng.normal(0,.07,(96,total.shape[1])).astype(np.float32)
    bias = np.log(total.mean(axis=0)+0.0001)
    params=[embedding,output,bias]
    moment=[np.zeros_like(p) for p in params]
    variance=[np.zeros_like(p) for p in params]
    t = 0
    snapshots=[]
    for epoch in range(1,22):
        for sample in np.array_split(rng.permutation(len(train)),int(np.ceil(len(train)/384))):
            design=predictors[idx[sample]]
            hidden=design @ embedding
            logits=hidden @ output + bias
            prob=np.concatenate([softmax(logits[:,:n_symptoms]),softmax(logits[:,n_symptoms:])],axis=1)
            error=(prob-total[sample])/len(sample)
            error[:,n_symptoms:] *= 0.3
            grads=[design.T@(error@output.T), hidden.T@error,error.sum(axis=0)]
            t+=1
            for p,g,m,v in zip(params,grads,moment,variance):
                m*=.9
                m+=.1*g
                v*=.999
                v+=.001*g*g
                p-=.003*np.sqrt(1-.999**t)/(1-.9**t)*m/(np.sqrt(v)+1e-8)
        if epoch in (12,21):
            logits = (predictors @ embedding) @ output + bias
            snapshots.append(np.concatenate([softmax(logits[:,:n_symptoms]),softmax(logits[:,n_symptoms:])],axis=1))
    estimated = np.mean(snapshots,axis=0)
    return drugs, counts, estimated[:,:n_symptoms], estimated[:,n_symptoms:]


def infer(train, query, features, labels, n_items, names):
    drugs, counts, symptoms, lengths = reverse_likelihood(train, features, labels, n_items, names)
    utility = drugs * (10 / (5 + drugs.sum(axis=1,keepdims=True)))
    log_prob = np.log(symptoms.clip(1e-9))
    log_size = np.log(lengths.clip(1e-9))
    keys = {}
    idx = [keys.setdefault(tuple(features[i]),len(keys)) for i in query]
    q,first = encode(list(keys),len(names))
    size = q.sum(axis=1).astype(int)
    results = {tag:[] for tag in ("balanced","sharp","broad")}
    for st in range(0,len(q),96):
        sl=slice(st,st+96)
        w=q[sl].copy()
        w[np.arange(len(w)),first[sl]]+=0.3
        loglike = (w@log_prob.T) / (w.sum(axis=1,keepdims=True)**.55)
        length_term = log_size[:,np.minimum(size[sl],4)-1].T
        for tag,temp,power in [("balanced",1.3,.65),("sharp",1.9,.65),("broad",1.0,1.0)]:
            posterior = softmax(temp*loglike + .7*length_term + power*np.log(counts))
            results[tag].append(posterior@utility)
    return {tag:np.vstack(parts)[idx] for tag,parts in results.items()}


def run(data, directory, folds):
    features,labels,test,n_items,names=load_dataset(data)
    directory.mkdir(parents=True,exist_ok=True)
    ids=np.array(sorted(labels))
    for fold in folds:
        train,q = (ids,[int(r["user_id"]) for r in test]) if fold=="test" else partition(ids,labels,fold)
        baseline=models(train,q,features,labels,names,n_items,neural=True)["blend8"]
        reverse=infer(train,q,features,labels,n_items,names)
        scores={"entry11":baseline}
        for name, pred in reverse.items():
            for weight in (.25,.5,.75):
                scores[f"{name}_{weight:g}"] = (1-weight)*baseline+weight*pred
        if fold=="test":
            for name,pred in scores.items():
                save_entry(directory/(name+".csv"),q,ranked(pred))
        else:
            values = {name:scores_by_row(ranked(pred),q,labels) for name,pred in scores.items()}
            print(fold,{name:round(v.mean(),6) for name,v in values.items()},flush=True)
            np.savez_compressed(directory/(fold+".npz"),ids=q,**values)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--folds",nargs="+",required=True)
    a=p.parse_args()
    run(a.data_root,a.output,a.folds)
