"""Source-fitted local classifier for ambiguous LoRa packet decisions."""
import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


TX_PAIRS=((38,39),(32,35),(33,34),(31,32),(37,38))
PAIRS=tuple((a-31,b-31) for a,b in TX_PAIRS)
WEIGHTS=(1,2,1,2,4,2,2)
BANDWIDTH=1.25
MAX_MARGIN=6.


@torch.no_grad()
def pair_features(model,x):
    raw=model.raw.encoder.features(x.flatten(0,1))
    raw_logits=model.raw.encoder.classify_features(raw).reshape(len(x),8,-1)
    trace,phase,physics=model.trace(x,with_packet_physics=True)
    aligned=model.encoder(trace.flatten(0,1)).reshape(len(x),8,-1)
    middle=aligned[:,1:-1].mean(1)
    first,tail=aligned[:,0],aligned[:,-1]
    edges=torch.cat((first-middle,tail-middle),dim=1)
    logits,hidden=model(x)
    return tuple(t.cpu().numpy() for t in (
        logits,raw_logits,model.head(aligned),torch.cat((phase,physics),dim=1),
        hidden,first,middle,tail,edges,
    ))


def collect_pair_features(model,inputs):
    batches=[pair_features(model,x) for x in inputs.split(64)]
    return tuple(np.concatenate(parts) for parts in zip(*batches))


def groups(features,a,b):
    _,raw,aligned,physics,hidden,first,middle,tail,edges=features
    local=np.concatenate((raw[:,:,b]-raw[:,:,a],aligned[:,:,b]-aligned[:,:,a]),axis=1)
    return local,physics,hidden,first,middle,tail,edges


def kernel(groups_a,groups_b):
    blocks=[np.exp(-BANDWIDTH*(cdist(a,b,'sqeuclidean')/a.shape[1]))
            for a,b in zip(groups_a,groups_b,strict=True)]
    return np.average(np.stack(blocks),axis=0,weights=WEIGHTS)


def fit_pair_readout(features,labels):
    arrays={}
    for i,(a,b) in enumerate(PAIRS):
        selected=(labels==a)|(labels==b)
        standard=[StandardScaler().fit(x[selected]) for x in groups(features,a,b)]
        bank=[s.transform(x[selected]) for s,x in zip(standard,groups(features,a,b),strict=True)]
        model=SVC(C=3,kernel='precomputed').fit(kernel(bank,bank),labels[selected])
        arrays[f'{i}_dual']=model.dual_coef_[0]
        arrays[f'{i}_bias']=model.intercept_[0]
        for j,(standardizer,values) in enumerate(zip(standard,bank,strict=True)):
            arrays[f'{i}_{j}_mean']=standardizer.mean_
            arrays[f'{i}_{j}_scale']=standardizer.scale_
            arrays[f'{i}_{j}_support']=values[model.support_]
    return arrays


def pair_predictions(features,arrays):
    logits=features[0]
    if not np.isfinite(logits).all():
        raise ValueError('Nonfinite LoRa packet logits')
    primary=logits.argmax(1)
    top2=np.sort(np.argsort(logits,axis=1)[:,-2:],axis=1)
    for i,(a,b) in enumerate(PAIRS):
        selected=(top2[:,0]==a)&(top2[:,1]==b)&(np.abs(logits[:,a]-logits[:,b])<=MAX_MARGIN)
        if not selected.any():
            continue
        queries=[]
        support=[]
        for j,x in enumerate(groups(features,a,b)):
            z=x[selected]
            z-=arrays[f'{i}_{j}_mean']
            z/=arrays[f'{i}_{j}_scale']
            queries.append(z)
            support.append(arrays[f'{i}_{j}_support'])
        score=kernel(queries,support)@arrays[f'{i}_dual']+arrays[f'{i}_bias']
        if not np.isfinite(score).all():
            raise ValueError('Nonfinite LoRa pair classifier score')
        primary[selected]=np.where(score>=0,b,a)
    return primary
