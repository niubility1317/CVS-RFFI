"""Paired, descriptive checks on analytical virtual_unseen.npy embeddings. No IQ or fitting."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import numpy as np


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-12)


def episodes(seed=2026122935):
    # The same 180 enrollment pairs and random draws as synthetic.schedule(HELD, 30).
    rng=np.random.default_rng(seed+100)
    for _ in range(30):
        families=rng.permutation(18).reshape(3,6)
        flips=rng.integers(2,size=(3,6))
        order=rng.permutation(6)
        for i in range(6):
            a,b=rng.choice(6,2,replace=False)
            fam=families[i%3]
            flip=flips[i%3] if i<3 else 1-flips[i%3]
            distant=np.setdiff1d(np.arange(18),fam)
            yield a,b,order[i],fam+18*flip,fam+18*(1-flip),np.r_[distant,distant+18]


def compare(positive,negative):
    return ((positive>negative)+.5*(positive==negative)).mean(-1)


def evaluate(x,seed=2026122935):
    if x.shape!=(6,36,11,160) or not np.isfinite(x).all():
        raise ValueError('Expected the frozen analytical held set')
    z=unit(x.astype(float))
    result={}
    for a,b,s,k,u,distant in episodes(seed):
        others=np.delete(np.arange(6),b)
        refs=z[a,k,:5].mean(1)
        mixed=z[others[:,None],k,0].mean(0)
        aligned=z[others[:,None],k,5+s].mean(0)
        for name,centers,query in [('clean_clean',refs,z[b,:,int(s%5)]),
                                   ('clean_sat',refs,z[b,:,5+s]),
                                   ('mixed_clean_sat',mixed,z[b,:,5+s]),
                                   ('mixed_sat_sat',aligned,z[b,:,5+s])]:
            sim=query@unit(centers).T
            top=sim.max(1)
            own=sim[k].diagonal()
            credit=(own==top[k])/(sim[k]==top[k,None]).sum(1)
            close=compare(top[k,None],top[u])
            far=compare(top[k,None],top[distant])
            pair=compare(own[:,None],sim[u].diagonal()[:,None])
            pair_far=compare(own[:,None],sim[distant].T)
            result.setdefault(name,[]).append([credit.mean(),close.mean(),far.mean(),
                (credit*close).mean(),(credit*far).mean(),pair.mean(),pair_far.mean(),
                own.mean(),sim[u].diagonal().mean(),sim[distant].mean()])
    keys='closed6 auc_sibling auc_other oscr_sibling oscr_other pair_sibling pair_other g sibling other'.split()
    for name,values in result.items():
        row=np.mean(values,axis=0)
        row[:7]*=100
        yield dict(condition=name,episodes=len(values),**dict(zip(keys,row)))


def distances(x):
    """All 30 ordered RX pairs, both directions for all 18 pairs of radios."""
    z=unit(x.astype(float))
    centers=unit(z[:,:,:5].mean(2))
    pool={}
    for a in range(6):
        for b in range(6):
            if a==b:
                continue
            r=centers[a]
            for idx in range(11):
                y=z[b,:,idx]
                n=np.roll(y,18,axis=0)
                same=np.sum((r-y)**2,axis=-1)
                negative=np.sum((r-n)**2,axis=-1)
                direction=np.sum(unit(r-np.roll(r,18,axis=0))*unit(y-n),axis=-1)
                score=(negative>same)+.5*(negative==same)
                key='clean' if idx<5 else 'practical'
                pool.setdefault(key,[]).append(np.stack([same,negative,direction,score]))
    for name,data in pool.items():
        a,b,c,d=np.concatenate(data,axis=1).mean(1)
        yield dict(view=name,comparisons=len(data)*36,same_rms=np.sqrt(a),sibling_rms=np.sqrt(b),
                   excess_squared_pct=100*(b-a)/a,cosine=c,paired_win=100*d)


def field_check():
    """Known nominal start, short-field residual from the project analytical model."""
    from experiments.pamf_open_ground import synthetic as synth
    rx=synth.synthesize(synth.HELD,'blend',True)
    return list(evaluate(field_embedding(rx)))


def field_embedding(rx):
    from experiments.pamf_open_ground import synthetic as synth
    iq=rx[:,:,:,0]+1j*rx[:,:,:,1]
    x=iq.reshape(-1,256)[:,40:160].astype(complex)
    x=synth.rotate(x,-synth.offset(x,20),1)
    f=np.fft.fft(x.reshape(-1,6,20).mean(1),axis=1)[:,(synth.T[synth.KEEP]//4)%20]/20
    f/=synth.SHORT[synth.KEEP]
    f=f/f.mean(1,keepdims=True)-1
    a=np.concatenate([f.real,f.imag],axis=1)
    z=np.pad(a,((0,0),(0,160-a.shape[1]))).reshape(6,36,11,160)
    return z


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('features',type=Path,help='Directory of per-arm held simulation tensors')
    parser.add_argument('output',type=Path)
    parser.add_argument('--field',action='store_true')
    parser.add_argument('--distances',type=Path)
    args=parser.parse_args()
    if args.distances:
        d=[dict(version=p.stem,**q) for p in sorted(args.features.glob('*.npy'))
           for q in distances(np.load(p,allow_pickle=False))]
        with args.distances.open('w',encoding='utf-8-sig',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=list(d[0]))
            w.writeheader()
            w.writerows(d)
    table=[dict(version=p.stem,**q) for p in sorted(args.features.glob('*.npy'))
           for q in evaluate(np.load(p,allow_pickle=False))]
    if args.field:
        table.extend(dict(version='analytic_field',**r) for r in field_check())
    with args.output.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


if __name__=='__main__':
    main()
