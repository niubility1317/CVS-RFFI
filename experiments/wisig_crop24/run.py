"""Frozen paper pair, generation-time group delay compensation. No new training."""
import concurrent.futures as cf
import multiprocessing as mp
import csv
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
import numpy as np

RUN="20261228-phase1-wisig-pgt2-crop24-m6-r01"
P=Path("/home/szu2070436088/2510044040/CV-SincNet")
ROOT=P/"runs"/RUN
OLD=P/"releases"/"20261223-phase1-pgt2-paper-wisig-lora-m20-r01-release"
ENGINE=P/"releases"/"cvs_residual_sixscene_20261002_r01"
OBS=P/"runs"/"20261019-phase1-external-dg-suite-m168-r01/data/observations/ManySig"
VROOT=P/"runs/20261023-phase1-practical-residual-full2x2-m600-r01/data/views"
GROUPS={"cross_rx":126000,"cross_both":42000}
SEEDS=(2026092701,2026092702,2026092703)
SCENES=("practical_high","practical_mid","practical_low_suburban","practical_high_urban","practical_mid_urban","practical_low_urban")
GPUS=(0,1,3,4,5,7)
def check(ok,msg):
    if not ok:raise ValueError(msg)
def read(p):return json.loads(p.read_text())
def save(p,obj):
    with p.open('x') as f:json.dump(obj,f,indent=2)
def ids():
    with np.load(OBS/'index.npz',allow_pickle=False) as ix:pool=ix['ids']
    out=[];pos=[]
    for group,n in GROUPS.items():
        folder=VROOT/('F0-'+group)
        m=read(folder/'manifest.json')
        check(m['status']=='VALIDATED_ONCE' and m['count']==n and m['seed']==392005
              and m['channel']=='residual/post_sync/noeq' and Path(m['observations_root'])==OBS
              and m['source_target_disjoint'] and m['receiver_disjoint'] and tuple(m['scenes'])==SCENES,'contract')
        with np.load(folder/'index.npz',allow_pickle=False) as ix:
            names=ix['ids'];idx=ix['positions']
            check(len(names)==n and np.array_equal(names,pool[idx]),'order')
            out.append(names);pos.append(idx)
    names=np.concatenate(out)
    check(len(set(names.tolist()))==168000,'duplicate sample')
    return names,np.concatenate(pos)

def chunk(task):
    j,start=task
    from leo_practical.channel import normalize_input,stable_seed,receiver_for_session
    from tail import ResidualChannel
    from experiments.cvs_sixscene_eval.views import configuration
    scene=SCENES[j];cfg=configuration(scene)
    hardware=receiver_for_session(cfg,2027,'virtual_target_session0')
    ix=positions[start:start+1000]
    clean=np.load(OBS/'clean.npy',mmap_mode='r')[ix].astype(np.float64)
    before=np.load(OBS/(scene+'.npy'),mmap_mode='r')[ix]
    y=np.empty((len(ix),280),np.complex64)
    for k,x in enumerate(clean):
        seed=stable_seed(392005,'phase1_full_six_fixed_20261002_v1',scene,str(names[start+k]))
        y[k],_=ResidualChannel(cfg,seed,hardware).process(normalize_input(x[0]+1j*x[1])[0])
    base=before[:,0]+1j*before[:,1]
    error=float(np.max(abs(base-y[:,:256])))
    check(error<=2.e-5 and np.isfinite(y).all(),f'old waveform mismatch {scene} {start} {error}')
    return j,start,y[:,24:].copy(),error

def generate():
    global positions,names
    sys.path[:0]=[str(ENGINE),str(ENGINE/'code')]
    names,positions=ids()
    np.save(ROOT/'ids.npy',names)
    dest=[np.lib.format.open_memmap(ROOT/(v+'.npy'),mode='w+',shape=(168000,256),dtype=np.complex64) for v in SCENES]
    errors=np.zeros(6)
    with cf.ProcessPoolExecutor(24,mp_context=mp.get_context('fork')) as pool:
        jobs=[(j,i) for i in range(0,168000,1000) for j in range(6)]
        for idx,(j,i,y,err) in enumerate(pool.map(chunk,jobs)):
            dest[j][i:i+len(y)]=y
            errors[j]=max(errors[j],err)
            if idx%60==59:print('GENERATED',idx+1,len(jobs),errors,flush=True)
    for d in dest:d.flush()
    save(ROOT/'generated.json',dict(count=len(names),scenes=SCENES,peak_error=errors.tolist(),crop=[24,280],truth_read=False))

def load():
    sys.path.insert(0,str(OLD))
    import pgt2_paper as plan
    import rx_run
    import torch
    plan.policy();rx_run.bind()
    net=plan.restore('wisig')
    models=list(plan.paper.readers('wisig'))
    check(tuple(m[0] for m in models)==SEEDS and tuple(plan.b.VIEWS[1:])==SCENES,'reader mismatch')
    return plan,net,models,torch

def predict(j):
    plan,net,models,t=load()
    with t.no_grad():
        if j==-1:
            x=t.randn(3,256,device='cuda',dtype=t.complex64)
        else:
            check(read(ROOT/'generated.json')['count']==168000,'not generated')
            data=np.load(ROOT/(SCENES[j]+'.npy'),mmap_mode='r')
        rows=[];probs=[]
        for i in range(0,3 if j==-1 else len(data),256):
            if j!=-1:x=plan.b.tensor(data[i:i+256].copy())
            a=[];handle=net.core.base.base.shift.register_forward_hook(lambda m,u,z:a.append(z.softmax(1)[:,1]))
            z=net(x)
            handle.remove()
            check(t.isfinite(z).all().item() and len(a)==1,'invalid G')
            probs.append(a[0].cpu())
            signals=t.cat([x,z])
            labels=t.stack([plan.decide(model,enc(signals),'wisig').reshape(2,len(x)).T for _,model,enc in models],1)
            rows.append(labels.byte().cpu())
            if i%16384==0:print('BATCH',j,i,flush=True)
        if j==-1:
            print('SMOKE PASS',tuple(rows[0].shape));return
        with (ROOT/(SCENES[j]+'.npz')).open('xb') as f:
            np.savez(f,pred=np.array(t.cat(rows).tolist(),dtype=np.uint8),p=np.array(t.cat(probs).tolist()))
        print('FROZEN',j,len(data),flush=True)

def validate(x,n):
    check(x.shape==(n,3,2) and x.dtype==np.uint8 and x.max()<6,'invalid predictions')
def score():
    check(read(ROOT/'complete.json')['scenes']==list(SCENES),'unfinished')
    preds=[];prob=[]
    for v in SCENES:
        with np.load(ROOT/(v+'.npz')) as f:
            x=f['pred'];u=f['p'];validate(x,168000)
            check(u.shape==(168000,) and np.isfinite(u).all(),'invalid timing')
            preds.append(x);prob.append(u)
    sys.path.insert(0,str(OLD))
    import pgt2_paper as plan
    import pagr_ablate_score as sc
    _,_,ix=sc.frozen(plan.ROOT/'wisig/main','wisig','main',GROUPS,plan)
    check(np.array_equal(np.concatenate(list(ix.values())),np.load(ROOT/'ids.npy')),'baseline IDs')
    old,_,y,groups=sc.checked_rows('wisig','main',plan)
    # raw / PGT2 from paper; aligned direct / aligned restored from this run
    allpred=np.concatenate([old[1:,:,:,::2],np.stack(preds)],axis=3)
    check(allpred.shape==(6,168000,3,4),'wrong matrix')
    rows=[];subs=[];groups['tx']=y
    for pop in GROUPS:
        sel=groups['split']==pop
        for j,v in enumerate(SCENES):
            for k,seed in enumerate(SEEDS):
                pred=allpred[j,sel,k];t=y[sel];hit=pred==t[:,None]
                row=dict(pop=pop,scene=v,seed=seed,n=len(t),p=float(prob[j][sel].mean()))
                for h in range(4):
                    cm=np.bincount(6*t.astype(int)+pred[:,h],minlength=36).reshape(6,6)
                    row['correct'+str(h)]=int(hit[:,h].sum())
                    row['f1_'+str(h)]=float(np.mean(2*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1),1))*100)
                for l,r in [(0,2),(1,3),(2,3),(0,1)]:
                    row[f'fix{l}{r}']=int((~hit[:,l]&hit[:,r]).sum())
                    row[f'harm{l}{r}']=int((hit[:,l]&~hit[:,r]).sum())
                rows.append(row)
                for axis in ['rx','day','tx']:
                    vals=groups[axis][sel]
                    for val in np.unique(vals):
                        mask=vals==val
                        subs.append([pop,v,seed,axis,val,mask.sum(),*hit[mask].sum(0)])
    with (ROOT/'per_seed.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (ROOT/'groups.csv').open('x') as f:
        w=csv.writer(f);w.writerow(['pop','scene','seed','axis','value','n','base','baseG','aligned','alignedG']);w.writerows(subs)
    save(ROOT/'scored.json',dict(truth_last=True,rows=len(rows),finished=time.time()))
    print('SCORED',len(rows))

def call(job,gpu=''):
    with (ROOT/(job+'.log')).open('x') as log:
        sp.run([sys.executable,'-Bu',__file__,job],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=sp.STDOUT,check=True)
def main():
    ROOT.mkdir()
    print('BEGIN',os.getpid(),time.time(),flush=True)
    call('smoke',GPUS[0])
    print('SMOKE_OK',flush=True)
    call('generate')
    free=[int(x) for x in sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()]
    check(min(free[g] for g in GPUS)>=4600,'insufficient memory')
    print('PREDICT',free,flush=True)
    with cf.ThreadPoolExecutor(6) as pool:list(pool.map(call,map(str,range(6)),GPUS))
    save(ROOT/'complete.json',dict(scenes=SCENES,seeds=SEEDS,truth_read=False,time=time.time()))
    call('score')
    print('DONE',time.time(),flush=True)

if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='main':main()
    elif cmd=='smoke':predict(-1)
    elif cmd=='generate':generate()
    elif cmd=='score':score()
    elif cmd in list('012345'):predict(int(cmd))
    else:raise ValueError(cmd)

