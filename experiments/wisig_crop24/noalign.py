"""F: D's raw initial condition throughout source training, calibration and deployment."""
import sys, os, csv, time, subprocess as sp
import concurrent.futures as cf
from functools import partial
from types import SimpleNamespace
import numpy as np
import run as ab
import cde
from run import SCENES, SEEDS, GROUPS, read, save, check

RUN='20261228-phase1-wisig-crop24-noalign-s2026122201-r01'
ROOT=ab.P/'runs'/RUN
BASE=cde.ROOT
GPUS=(0,1,7)
SIDE='wisig'

def raw(y):
    # Constant compatibility inputs to the existing context and cycle layers.
    # No predictor, no teacher timing and no learned shift in the student.
    return y,y.real.new_tensor([0.,-1000.]).expand(len(y),2)

def strip(net):
    import torch
    context=net.core.base.context
    net.core.base=torch.nn.Module()
    net.core.base.context=context
    net.core.observe=raw
    net.core.align_wave=raw
    check(all(not k.startswith('core.base.') or k.startswith('core.base.context.') for k in net.state_dict()),'timing state survived')
    return net

def factory(k,n,teacher):
    import pagr_direct as q
    return strip(q.student(k,n,teacher))

def groups(net):
    import twc_frequency
    return twc_frequency.groups(net.core)

def accumulate(net,k,aux,data,reader,transform,side,progress):
    import pagr_direct as q
    # Make the original warmup a strict identity and all three early losses zero.
    data['initial'],data['logit']=raw(data['y'])
    loss,log=q.accumulate(net,k,aux,data,reader,transform,side,progress)
    if progress<=1/4800:
        check(log[-3:].abs().max().item()<1e-7,'timing losses must vanish')
    return loss,log

def signature(side,k):
    import pagr_direct_run as direct
    return dict(direct.signature(side,k),variant='F',initial='raw',cache=str(BASE),timing_head=False)

def validate(side,k,meta):
    check(all(meta.get(key)==value for key,value in signature(side,k).items()) and
          0<meta['parameters']<558715 and meta['steps']==4800,'wrong F training state')

def deploy():
    import torch
    from pagr_edit_balance import EditBalance
    class NoAlignment(EditBalance):
        def forward(self,y):
            import btl1_adaptive as adaptive
            from pagr_edit_balance import render
            out,dirs,x,g=adaptive.packet(self,y)
            return render((out,dirs,x[:,:-1],g),self.adjust,self.recipe)
    net=strip(NoAlignment('PGT2',256))
    net.adjust=torch.nn.Linear(74,4)
    return net

def source(direct):
    return partial(direct.source,name='LCF1',root=BASE)

def fit():
    direct,t=cde.modules()
    from fit import export,load
    from sfx5_mobile import size
    import btl1_residual as btl
    import btl1_adaptive as adaptive
    d=ROOT/SIDE
    d.mkdir()
    ids=direct.physical(SIDE)
    data=source(direct)
    direct.bank.fit(SIDE,'C0',root=ROOT,factory=factory,recipe=SimpleNamespace(groups=groups,NAMES=direct.q.NAMES),
        signature=signature,validate=validate,parent_loader=partial(direct.parent,name='LCF1'),
        source_loader=data,full_teacher=True,accumulate=accumulate)
    student=load(d/'C0/final.pt',strip(btl.Student('BLR22',256))).cuda().eval().requires_grad_(False)
    def batches():
        for j in range(16):
            obj=data(SIDE,j,ids)['data']
            for i in range(0,3900,128):
                yield obj['y'][i:i+128].cuda(),obj['final'][i:i+128].cuda()
            print('CALIBRATE',j+1,flush=True)
    coeff,count=adaptive.fit(student,batches())
    check(count==62400 and coeff.shape==(4,76) and coeff.isfinite().all() and not coeff[:,74].any(),'invalid zero-column fit')
    net=deploy()
    net.core.load_state_dict(student.core.state_dict(),strict=True)
    with t.no_grad():
        net.adjust.weight.copy_(coeff[:,:74])
        net.adjust.bias.copy_(coeff[:,-1])
    dest=d/'F'
    dest.mkdir()
    export(dest/'final.pt',net.eval().requires_grad_(False))
    info=read(d/'C0/frozen.json')
    validate(SIDE,'C0',info)
    info.update(**size(net),key='F',recipe=list(net.recipe),calibration_count=count,
                file_bytes=(dest/'final.pt').stat().st_size,crop=[24,280])
    save(dest/'frozen.json',info)

def restore():
    from fit import load
    from sfx5_mobile import size
    path=ROOT/SIDE/'F'
    meta=read(path/'frozen.json')
    net=load(path/'final.pt',deploy()).eval().requires_grad_(False)
    check(meta['variant']=='F' and meta['calibration_count']==62400 and meta['steps']==4800
        and meta['parameters']==size(net)['parameters'] and meta['timing_head'] is False,'incomplete F')
    return net.cuda()

def smoke():
    plan,old,readers,t=ab.load()
    direct=plan.direct
    ids=direct.physical(SIDE)
    data=source(direct)(SIDE,0,ids)['data']
    x=data['y'][:5].cuda()
    with t.no_grad():
        # Structural removal with original remaining weights must reproduce D.
        ref=cde.cd(old,x,t)[1]
        f=deploy()
        strip(old)
        f.core.load_state_dict(old.core.state_dict(),strict=True)
        f.adjust.weight.copy_(old.adjust.weight[:,:74])
        f.adjust.bias.copy_(old.adjust.bias)
        t.testing.assert_close(f.cuda().eval()(x),ref,atol=2e-5,rtol=2e-5)
    teacher=direct.parent(SIDE,name='LCF1')
    t.manual_seed(cde.SEED)
    model=factory('C0',256,teacher).cuda()
    reader,_,transform,guard=direct.bank.first.frozen_reader(SIDE)
    aux=t.nn.Linear(64,128).cuda()
    early,late=groups(model)
    ix,pack=next(direct.bank.bank.batches(t.Generator().manual_seed(cde.SEED)))
    batch={k:v[ix].cuda() for k,v in data.items()}
    batch['clean_scores']=source(direct)(SIDE,0,ids)['clean'][pack].cuda()
    loss,log=accumulate(model,'C0',aux,batch,reader,transform,SIDE,1/4800)
    check(log.isfinite().all() and all(p.grad is not None for p in early+late),'missing gradient')
    guard.end_reader(reader)
    print('SOURCE SMOKE PASS D parity, F backward',float(loss),flush=True)

def predict(j):
    direct,t=cde.modules()
    import pgt2_paper as plan
    net=restore()
    readers=list(plan.paper.readers(SIDE))
    check(tuple(k for k,_,_ in readers)==SEEDS and tuple(plan.b.VIEWS[1:])==SCENES,'reader order')
    if j<0:
        data=source(direct)(SIDE,0,direct.physical(SIDE))['data']['y'][:4].cuda()
    else:
        data=np.load(ab.ROOT/(SCENES[j]+'.npy'),mmap_mode='r')
        check(data.shape==(168000,256),'wrong crop')
    rows=[]
    with t.no_grad():
        for i in range(0,len(data),256):
            x=data if j<0 else plan.b.tensor(data[i:i+256].copy())
            y=net(x)
            check(t.isfinite(y).all().item(),'nonfinite')
            rows.append(t.stack([plan.decide(m,enc(y),SIDE).reshape(len(x)) for _,m,enc in readers],1).byte().cpu())
            if i%16384==0:print('BATCH',j,i,flush=True)
    if j<0:
        print('FROZEN F SMOKE PASS');return
    pred=np.array(t.cat(rows).tolist(),dtype=np.uint8)[:,:,None]
    cde.validate(pred,1)
    with (ROOT/(SCENES[j]+'.npz')).open('xb') as f:np.savez(f,pred=pred)

def score():
    for d in [ROOT,BASE/'E']:
        m=read(d/'complete.json')
        check(m['scenes']==list(SCENES) and m['seeds']==list(SEEDS),'unfinished or wrong reader order')
    preds=[]
    for v in SCENES:
        with np.load(BASE/'E'/(v+'.npz')) as e,np.load(ROOT/(v+'.npz')) as f:
            cde.validate(e['pred'],1);cde.validate(f['pred'],1)
            preds.append(np.concatenate((e['pred'],f['pred']),axis=2))
    sys.path.insert(0,str(ab.OLD))
    import pgt2_paper as plan, pagr_ablate_score as sc
    _,_,ix=sc.frozen(plan.ROOT/'wisig/main',SIDE,'main',GROUPS,plan)
    check(np.array_equal(np.concatenate(list(ix.values())),np.load(ab.ROOT/'ids.npy')),'IDs')
    _,_,y,groups=sc.checked_rows(SIDE,'main',plan)
    groups['tx']=y
    rows=[];extra=[]
    for pop,n in GROUPS.items():
        sel=groups['split']==pop
        check(sel.sum()==n,'population')
        for j,v in enumerate(SCENES):
            pred=preds[j][sel]
            hit=pred==y[sel,None,None]
            for k,seed in enumerate(SEEDS):
                h=hit[:,k]
                row=dict(pop=pop,scene=v,seed=seed,n=n,fix=int((~h[:,0]&h[:,1]).sum()),harm=int((h[:,0]&~h[:,1]).sum()))
                for i,c in enumerate('EF'):
                    row[c]=int(h[:,i].sum())
                    cm=np.bincount(6*y[sel].astype(int)+pred[:,k,i],minlength=36).reshape(6,6)
                    row['f1'+c]=float((2*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1),1)).mean())
                rows.append(row)
            for axis in ('tx','rx','day'):
                vals=groups[axis][sel]
                for val in np.unique(vals):
                    mask=vals==val
                    extra.append([pop,v,axis,val,int(mask.sum()),*hit[mask].sum((0,1))])
    with (ROOT/'per_seed.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (ROOT/'groups.csv').open('x') as f:
        w=csv.writer(f);w.writerow(['pop','scene','axis','value','packets','E','F']);w.writerows(extra)
    save(ROOT/'scored.json',dict(truth_last=True,rows=len(rows),columns='EF'))
    print('SCORED',len(rows))

def call(job,gpu=''):
    if gpu!='':
        free=sp.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()
        check(int(free[gpu])>=(9000 if job in ('fit','smoke') else 4600),'GPU memory')
    with (ROOT/(job+'.log')).open('x') as f:
        sp.run([sys.executable,'-Bu',__file__,job],stdout=f,stderr=sp.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),check=True)

def main():
    ROOT.mkdir()
    print('BEGIN',os.getpid(),time.time(),flush=True)
    call('smoke',GPUS[0])
    print('SMOKE PASS',flush=True)
    call('fit',GPUS[0])
    call('check',GPUS[0])
    print('FROZEN',time.time(),flush=True)
    def work(i):
        for j in range(i,6,len(GPUS)):call(str(j),GPUS[i])
    with cf.ThreadPoolExecutor(len(GPUS)) as pool:list(pool.map(work,range(len(GPUS))))
    save(ROOT/'complete.json',dict(scenes=SCENES,seeds=SEEDS,time=time.time(),aligned_root=str(ab.ROOT)))
    call('score')
    print('FINISHED',time.time(),flush=True)

if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='main':main()
    elif cmd=='smoke':smoke()
    elif cmd=='fit':fit()
    elif cmd=='check':predict(-1)
    elif cmd=='score':score()
    elif cmd in list('012345'):predict(int(cmd))
    else:raise ValueError(cmd)
