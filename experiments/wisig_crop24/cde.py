"""Matched C/D and source-only aligned PGT2 re-fit. Original run.py is read-only."""
import sys, os, time, csv, subprocess as sp, concurrent.futures as futures
from pathlib import Path
import numpy as np
import run as ab
from run import SCENES, SEEDS, GROUPS, check, read, save

RUN="20261228-phase1-wisig-crop24-cde-m3-r01"
ROOT=ab.P/"runs"/RUN
GPUS=(0,1,3,5,7)
TRAIN=5
SEED=2026122201

def zero_shift(m,args,v):
    return v.new_tensor([0.,-1000.]).expand_as(v)

def cd(net,x,t):
    h=net.core.base.base.shift.register_forward_hook(zero_shift)
    try:
        c=net(x)
        net.core.observe=lambda y:(y,y.real.new_tensor([0.,-1000.]).expand(len(y),2))
        try:
            d=net(x)
        finally:
            del net.core.observe
    finally:
        h.remove()
    return c,d

def validate(pred,k):
    check(pred.shape==(168000,3,k) and pred.dtype==np.uint8 and pred.max()<6,'prediction shape/class')

def predict(mode,j):
    plan,net,readers,t=ab.load()
    if mode=='E':
        from fit import load
        path=ROOT/'wisig/PGT2'
        check(read(path/'frozen.json')['steps']==4800,'incomplete training')
        load(path/'final.pt',net)
    if j>=0:
        check(read(ab.ROOT/'generated.json')['crop']==[24,280],'wrong crop')
        data=np.load(ab.ROOT/(SCENES[j]+'.npy'),mmap_mode='r')
        check(data.shape==(168000,256),'window shape')
    rows=[];probs=[]
    with t.no_grad():
        for i in range(0,3 if j<0 else len(data),256):
            x=t.randn(3,256,device='cuda',dtype=t.complex64) if j<0 else plan.b.tensor(data[i:i+256].copy())
            if mode=='CD':
                z=cd(net,x,t)
                if j<0:
                    h=net.core.base.base.shift.register_forward_hook(zero_shift)
                    initial,logit=net.core.observe(x)
                    h.remove()
                    check(not logit.softmax(1)[:,1].any() and not t.equal(initial,x),'C not distinct')
                    for u,v in zip((initial,x),z):
                        parts=plan.gain.packet_features(u,logit,*net.run(x,u,logit))
                        t.testing.assert_close(v,plan.render(parts,net.adjust,net.recipe))
            else:
                h=net.core.base.base.shift.register_forward_hook(lambda m,a,v:probs.append(v.softmax(1)[:,1].cpu()))
                z=(net(x),)
                h.remove()
            signals=t.cat(z)
            check(t.isfinite(signals).all().item(),'nonfinite IQ')
            rows.append(t.stack([plan.decide(m,enc(signals),'wisig').reshape(len(z),len(x)).T for _,m,enc in readers],1).byte().cpu())
            if i%16384==0:print('BATCH',mode,j,i,flush=True)
    if j<0:
        print('SMOKE PASS',mode,rows[0].shape,flush=True)
        return
    pred=np.array(t.cat(rows).tolist(),dtype=np.uint8)
    validate(pred,len(mode))
    with (ROOT/mode/(SCENES[j]+'.npz')).open('xb') as f:
        np.savez(f,pred=pred,p=np.array(t.cat(probs).tolist()) if probs else np.empty(0))
    print('FROZEN',mode,j,flush=True)

def waves(task):
    from leo_practical.channel import normalize_input,stable_seed,receiver_for_session
    from experiments.cvs_sixscene_eval.views import configuration
    from tail import ResidualChannel
    idx,x=task
    a=np.empty((2,len(x),6,280),np.complex64)
    for k,v in enumerate(SCENES):
        cfg=configuration(v)
        rx=receiver_for_session(cfg,SEED,'source_crop24')
        for n,(pid,row) in enumerate(zip(idx,x)):
            seed=stable_seed(SEED,'train_crop24',v,str(pid))
            u=normalize_input(row.astype(np.complex128))[0]
            for r in range(2):
                channel=ResidualChannel(cfg,seed,rx)
                if r:channel.latent.rngs['noise']=np.random.default_rng(stable_seed(seed,'noise2'))
                a[r,n,k]=channel.process(u)[0]
    return a

def modules():
    sys.path.insert(0,str(ab.OLD))
    import pgt2_paper as plan, rx_run, torch
    plan.policy()
    rx_run.bind()
    return plan.direct,torch

def generate():
    direct,t=modules()
    ids=direct.physical('wisig')
    sys.path[:0]=[str(ab.ENGINE),str(ab.ENGINE/'code')]
    import multiprocessing as mp
    with futures.ProcessPoolExecutor(10,mp_context=mp.get_context('spawn')) as pool:
        for j in range(16):
            obj=direct.source('wisig',j,ids,name='LCF1')
            x=np.array(obj['data']['y'][-300:].tolist(),dtype=np.complex64)
            ix=obj['ids'].tolist()
            a=np.concatenate(list(pool.map(waves,[(ix[i:i+15],x[i:i+15]) for i in range(0,300,15)])),axis=1)
            check(a.shape==(2,300,6,280) and np.isfinite(a).all() and not np.array_equal(a[0],a[1]),'invalid source')
            np.savez(ROOT/f'source{j}.npz',a=a.reshape(-1,280),x=x,ids=ix)
            print('SOURCE WAVES',j,flush=True)

def fit():
    direct,t=modules()
    from fit import export
    from pagr_edit_balance import EditBalance
    from sfx5_mobile import size
    ids=direct.physical('wisig')
    dest=ROOT/'wisig'
    dest.mkdir()
    name='LCF1'
    teacher=direct.parent('wisig',name=name).cuda()
    reader,_,transform,guard=direct.bank.first.frozen_reader('wisig')
    with t.no_grad():
        for j in range(16):
            with np.load(ROOT/f'source{j}.npz') as f:
                ix=direct.bank.packet_ids(j,ids)
                check(ix.tolist()==f['ids'].tolist(),'wrong source packet order')
                a=t.tensor(f['a'].tolist(),dtype=t.complex64)
                x=t.tensor(f['x'].tolist(),dtype=t.complex64)
            # Same realization. Teacher in its trained window, student sees the complete aligned window.
            old=t.cat((a[:,:256],x))
            y=t.cat((a[:,24:],x))
            clean=t.cat([direct.b.forward(reader,transform(v.cuda()),'wisig')[0].cpu() for v in x.split(128)])
            parts=[{k:u.cpu() for k,u in direct.supervise(teacher,name,v.cuda(),reader,transform,'wisig').items()} for v in old.split(128)]
            data={k:t.cat([p[k] for p in parts]) for k in parts[0]}
            data['logit'][:]=t.tensor([8.,-8.])
            check(all(len(v)==3900 and v.isfinite().all() for v in data.values()) and clean.isfinite().all(),'teacher')
            with (dest/f'LCF1_{j}.pt').open('xb') as f:
                t.save(dict(side='wisig',shard=j,teacher=str(direct.teacher_path('wisig',name)),ids=ix,data=dict(y=y,**data),clean=clean),f)
            print('SUPERVISED',j,flush=True)
    guard.end_reader(reader)
    del teacher,reader,parts,data
    t.cuda.empty_cache()
    direct.fit('wisig','C0',root=ROOT,cache=ROOT)
    model,coeff,count,seconds=direct.calibrate('wisig','C0',root=ROOT,cache=ROOT)
    check(count==62400 and coeff.shape==(4,76) and coeff.isfinite().all(),'calibration')
    net=EditBalance('PGT2',256)
    net.core.load_state_dict(model.core.state_dict(),strict=True)
    with t.no_grad():
        net.adjust.weight.copy_(coeff[:,:-1])
        net.adjust.bias.copy_(coeff[:,-1])
    path=dest/'PGT2'
    path.mkdir()
    export(path/'final.pt',net.eval().requires_grad_(False))
    info=read(dest/'C0/frozen.json')
    direct.validate('wisig','C0',info)
    info.update(**size(net),key='PGT2',recipe=list(net.recipe),calibration_count=count,calibration_seconds=seconds,
                file_bytes=(path/'final.pt').stat().st_size,crop=[24,280],teacher_crop=[0,256],timing_target=[8,-8])
    save(path/'frozen.json',info)

def score(mode):
    path=ROOT/mode
    check(read(path/'complete.json')['scenes']==list(SCENES) and read(ab.ROOT/'complete.json')['scenes']==list(SCENES),'incomplete predictions')
    new=[];prior=[];prob=[];pe=[]
    for v in SCENES:
        with np.load(path/(v+'.npz')) as f,np.load(ab.ROOT/(v+'.npz')) as g:
            validate(f['pred'],len(mode));validate(g['pred'],2)
            new.append(f['pred']);prior.append(g['pred']);prob.append(g['p'])
            if mode=='E':
                check(f['p'].shape==(168000,) and np.isfinite(f['p']).all(),'E timing')
                pe.append(f['p'])
    sys.path.insert(0,str(ab.OLD))
    import pgt2_paper as plan, pagr_ablate_score as sc
    _,_,ix=sc.frozen(plan.ROOT/'wisig/main','wisig','main',GROUPS,plan)
    check(np.array_equal(np.concatenate(list(ix.values())),np.load(ab.ROOT/'ids.npy')),'ID mismatch')
    old,_,y,groups=sc.checked_rows('wisig','main',plan)
    cols='ARB'+mode
    pred=np.concatenate([old[1:,:,:,2:3],np.stack(prior),np.stack(new)],axis=3)
    groups['tx']=y
    rows=[];extra=[]
    for pop in GROUPS:
        sel=groups['split']==pop
        for j,v in enumerate(SCENES):
            hit=pred[j,sel]==y[sel,None,None]
            p=prob[j][sel]
            for k,seed in enumerate(SEEDS):
                h=hit[:,k]
                row=dict(pop=pop,scene=v,seed=seed,n=len(h),p=float(p.mean()))
                if pe:row.update(pE=float(pe[j][sel].mean()),highE=int((pe[j][sel]>.5).sum()))
                for i,c in enumerate(cols):
                    row[c]=int(h[:,i].sum())
                    cm=np.bincount(6*y[sel].astype(int)+pred[j,sel,k,i],minlength=36).reshape(6,6)
                    row['f1'+c]=float((2*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1),1)).mean())
                for i,c in enumerate(cols):
                    for l in range(i+1,len(cols)):
                        row['fix'+c+cols[l]]=int((~h[:,i]&h[:,l]).sum())
                        row['harm'+c+cols[l]]=int((h[:,i]&~h[:,l]).sum())
                rows.append(row)
            for axis,vals in [('pB_high',p>.5)]+[(k,groups[k][sel]) for k in ('rx','day','tx')]:
                for val in np.unique(vals):
                    mask=vals==val
                    extra.append([pop,v,axis,val,int(mask.sum()),*hit[mask].sum((0,1))])
    with (path/'per_seed.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (path/'groups.csv').open('x') as f:
        w=csv.writer(f);w.writerow(['pop','scene','axis','value','packets',*cols]);w.writerows(extra)
    save(path/'scored.json',dict(rows=len(rows),truth_last=True,columns=cols))
    print('SCORED',mode,len(rows),flush=True)

def call(job,gpu=''):
    if gpu!='':
        free=sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()
        check(int(free[gpu])>=(9000 if job=='fit' else 4600),'insufficient GPU memory')
    with (ROOT/(job+'.log')).open('x') as f:
        sp.run([sys.executable,'-Bu',__file__,job],stdout=f,stderr=sp.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),check=True)

def evaluate(mode,gpus):
    path=ROOT/mode
    path.mkdir()
    def work(i):
        for j in range(i,6,len(gpus)):call(mode+str(j),gpus[i])
    with futures.ThreadPoolExecutor(len(gpus)) as pool:list(pool.map(work,range(len(gpus))))
    save(path/'complete.json',dict(scenes=SCENES,seeds=SEEDS,time=time.time()))
    call('score'+mode)
    print('DONE',mode,time.time(),flush=True)

def train():
    call('generate')
    call('fit',TRAIN)
    call('smokeE',TRAIN)

def main():
    ROOT.mkdir()
    print('BEGIN',os.getpid(),time.time(),flush=True)
    call('smoke',TRAIN)
    print('SMOKE PASS',flush=True)
    with futures.ThreadPoolExecutor(2) as pool:
        task=pool.submit(train)
        other=pool.submit(evaluate,'CD',[g for g in GPUS if g!=TRAIN])
        task.result()
        other.result()
    evaluate('E',GPUS)
    print('FINISHED',time.time(),flush=True)

if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='main':main()
    elif cmd=='generate':generate()
    elif cmd=='fit':fit()
    elif cmd in ('smoke','smokeE'):predict('CD' if cmd=='smoke' else 'E',-1)
    elif cmd in ('scoreCD','scoreE'):score(cmd[5:])
    elif cmd[:-1] in ('CD','E') and cmd[-1] in '012345':predict(cmd[:-1],int(cmd[-1]))
    else:raise ValueError(cmd)
