"""Controlled source-only CPAR diagnostics and a separate, conditional evaluation."""
import os
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.fast_transfer import to_tensor
from .rffi_models import CPAR,ModReLU,ComplexConv,augment,prototypes,distance
from .rffi_ground import context,tensor,sat_data,draw_batches,cpar_step,pseudo_loss,ground_eval

ARMS=('base','noise','init','both','centered','temporal')
PAPER_ARCHITECTURE=('base','noise','init','both')


def profile(arm):
    return 'paper' if arm in ('base','init') else 'high_snr'


class Student(CPAR):
    def __init__(self,arm,bias):
        super().__init__()
        require(arm in ARMS,'Unknown intervention')
        if arm in ('init','both','centered','temporal'):
            for m in self.modules():
                if isinstance(m,ModReLU):
                    nn.init.constant_(m.bias,bias)
        if arm=='temporal':
            # Preserve 4 ordered local intervals, without adding an auxiliary classifier.
            self.body[7]=nn.AdaptiveAvgPool1d(4)
            self.body[8]=ComplexConv(72,32,1)
        self.norm=nn.BatchNorm1d(128) if arm in ('centered','temporal') else nn.Identity()

    def forward(self,x):
        r,i=self.body(x).chunk(2,1)
        magnitude=(r.square()+i.square()+1e-12).sqrt().flatten(1)
        return F.normalize(self.norm(magnitude),dim=1)


def eligible(record,c):
    return (record['train']>=c['source_train_min'] and record['val']>=c['source_v_min'] and
            min(record['tx'])>=c['source_tx_min'] and record['step']>400)


def choose(records,c):
    # Prefer the least modified passing implementation, never the best target score.
    for arm in PAPER_ARCHITECTURE:
        valid=[r for r in records[arm] if eligible(r,c)]
        if valid:
            return dict(arm=arm,record=max(valid,key=lambda x:(x['val'],-x['step'])))
    return None


def setup():
    cfg,project,root,contract,files=context()
    require(tuple(cfg['methods'])==ARMS and cfg['cpar']['steps']==4200 and
            cfg['train']==dict(pl_start_step=401,pl_weight=1,pl_threshold=.95,u_ratio=2,sat_weight=.68),
            'Wrong diagnostic protocol')
    from experiments.pamf_open_ground.source import frozen,ground_context,source_rows
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    rt,_,_=ground_context(project)
    teacher=frozen(rt,contract,'cuda:0')
    with torch.no_grad():
        require(torch.isfinite(teacher.features(torch.randn(2,2,256,device='cuda'))).all(),'Source smoke')
    del teacher
    torch.cuda.empty_cache()
    torch.manual_seed(cfg['seed'])
    raw,l,rx,day=source_rows(files,contract,'L_s')
    v,order,vr,vd=source_rows(files,contract,'V')
    idx=l.transpose(1,0,2).ravel()
    return cfg,project,root,contract,files,(raw,idx,rx,day),(v,order,vr,vd)


@torch.no_grad()
def evaluate(model,x,v,profile_name,seed):
    model.eval()
    # Keep future SGD draws identical across observation points.
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(seed+1)
        weak=torch.cat([model(augment(t,8,False,profile_name)) for t in x.split(32)])
        bank,scale=prototypes(weak.view(6,1050,8,-1),2)
    z=torch.cat([model(t) for t in x.split(256)])
    w=torch.cat([model(t) for t in v.split(256)])
    y=torch.arange(6,device=x.device).repeat_interleave(1050)
    vy=torch.arange(6,device=x.device).repeat_interleave(300).repeat(15)
    def stats(h,labels):
        d=distance(h,bank,scale)
        ok=(d.argmin(1)==labels)
        return float(ok.float().mean()),[(ok[labels==j].float().mean()).item() for j in range(6)]
    a,_=stats(z,y)
    b,tx=stats(w,vy)
    h=x[torch.arange(0,len(x),15,device=x.device)]
    trace=[]
    for i,layer in enumerate(model.body):
        h=layer(h)
        if i in (6,7,8):
            re,im=h.chunk(2,1)
            m=F.normalize((re.square()+im.square()+1e-12).sqrt().flatten(1),dim=1)
            trace.append(float(m.var(0).sum()))
    model.train()
    return dict(train=a,val=b,tx=tx,scatter=float(z.var(0).sum()),trace=trace,
                prototype_cosine=float((bank@bank.T)[~torch.eye(6,dtype=torch.bool,device=x.device)].mean()),
                scale=scale.tolist(),val_cosine=float(((w@bank.T).argmax(1)==vy).float().mean()))


def train(arm):
    cfg,project,root,contract,files,data,validation=setup()
    raw,idx,rx,day=data
    v,order,_,_=validation
    dest=root/arm
    dest.mkdir()
    print('PROBE_PASS',arm,flush=True)
    c=dict(cfg['cpar'],profile=profile(arm))
    started=perf_counter()
    x=tensor(raw[idx])
    val=tensor(v[order.ravel()])
    extra,slots=sat_data(raw,idx,rx,day,contract['role_ids']['L_s'],cfg['train_augment_seed'])
    sat=tensor(extra)
    with np.load(files/'U_s_index.npz',allow_pickle=False) as f:
        require(f['ids'].tolist()==contract['role_ids']['U_s'],'Wrong unlabeled roles')
    u=tensor(np.load(files/'U_s_x.npy',allow_pickle=False))
    require(u.shape==(56700,2,256) and torch.bincount(slots).tolist()==[1050]*6,'Unpaired source')
    net=Student(arm,c['bias']).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    start=perf_counter()
    records=[]
    seen=np.zeros(len(u),bool)
    exp=torch.zeros(6,dtype=torch.long,device=x.device)
    steps=count=0
    hist=torch.zeros(6,dtype=torch.long,device=x.device)
    top=0
    total=torch.zeros(5,device=x.device)
    begin=0
    print('SAT_READY',arm,len(x),flush=True)
    for epoch,groups in draw_batches(cfg['seed'],c,401):
        for ix,ui in groups:
            j=to_tensor(ix,x.device,np.int64)
            exp.scatter_add_(0,slots[j],torch.ones_like(j))
            ce,aux,logits,proto=cpar_step(net,x[j],sat[j],c)
            pl=conf=ce.new_zeros(())
            if ui is not None:
                ux=u[to_tensor(ui,x.device,np.int64)]
                pl,t,conf=pseudo_loss('cpar',(net,),ux,proto,.95)
                hist+=t
                count+=len(ui)
                seen[ui]=True
            opt.zero_grad(set_to_none=True)
            (ce+aux+pl).backward()
            opt.step()
            steps+=1
            total+=torch.stack([ce.detach(),aux.detach(),pl.detach(),
                                (logits.argmax(1)==j//1050).float().mean(),conf/60])
            if steps not in (50,200,400,800,1260,2100,3150,4200):
                continue
            ce0,con,pl0,acc,confidence=(total/(steps-begin)).tolist()
            total.zero_()
            begin=steps
            require(np.isfinite([ce0,con,pl0,acc]).all(),'Nonfinite training')
            rec=dict(step=steps,epoch=epoch,ce=ce0,supcon=con,pseudo_loss=pl0,batch_accuracy=acc,
                     u_seen=count,unique_u=int(seen.sum()),accepted=int(hist.sum()),accepted_by_tx=hist.tolist(),
                     confidence=confidence,sat_exposure=exp.tolist(),
                     **evaluate(net,x,val,c['profile'],cfg['seed']))
            records.append(rec)
            if steps==800 or (eligible(rec,c) and rec['val']>top):
                with (dest/f'step-{steps}.pt').open('xb') as file:
                    torch.save(net.state_dict(),file)
                if eligible(rec,c):
                    top=rec['val']
            print('GROUND',arm,steps,round(rec['train'],5),round(rec['val'],5),
                  round(min(rec['tx']),5),round(rec['scatter'],6),int(hist.sum()),flush=True)
            write(dest/f'ground-{steps}.json',rec)
    require(steps==4200 and count==228000 and seen.all() and exp.tolist()==[21000]*6,'Training coverage')
    write(dest/'source.json',dict(arm=arm,seed=cfg['seed'],profile=c['profile'],history=records,
            setup_s=start-started,seconds=perf_counter()-start,peak_mib=torch.cuda.max_memory_reserved()/2**20,
            query_read=False,ground_test_read=False,parameters=sum(t.numel() for t in net.parameters())))


def deploy():
    cfg,project,root,contract,files,data,validation=setup()
    runs={a:read(root/a/'source.json') for a in ARMS}
    choice=choose({a:v['history'] for a,v in runs.items()},cfg['cpar'])
    require(choice is not None and choice==read(root/'choice.json'),'No eligible ground model')
    arm=choice['arm']
    rec=choice['record']
    config=dict(cfg['cpar'],profile=profile(arm))
    cfg['cpar']=config
    dst=root/'cpar'
    dst.mkdir()
    # Strict loading into Table 1 excludes both source-only architecture probes.
    net=CPAR().cuda().eval()
    source=root/arm/f"step-{rec['step']}.pt"
    net.load_state_dict(torch.load(source,map_location='cpu',weights_only=True))
    raw,idx,_,_=data
    v,order,vr,vd=validation
    x=tensor(raw[idx])
    verify=evaluate(net,x,tensor(v[order.ravel()]),config['profile'],cfg['seed'])
    require(eligible(dict(verify,step=rec['step']),config),'Restored source model failed')
    net.eval()
    write(dst/'ground_verified.json',verify)
    print('ELIGIBLE_RESTORED',arm,rec['step'],verify['train'],verify['val'],flush=True)
    info=dict(arm=arm,method='cpar',selected_steps=rec['step'],selected_epoch=rec['epoch'],
              sat_exposure=rec['sat_exposure'],profile=config['profile'],checkpoint=str(source.relative_to(root)),
              parameters=runs[arm]['parameters'],state_bytes=source.stat().st_size)
    ground_eval('cpar',cfg,project,contract,files,dst,(net,),x,v,order,vr,vd,info)
    from .rffi_transfer import transfer
    transfer('cpar',cfg,project,dst,(net,))
    write(dst/'predicted.json',dict(method='cpar',seed=cfg['seed'],truth_read=False,query_fit=False,
          gpu=os.environ['CUDA_VISIBLE_DEVICES'],peak_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=='__main__':
    deploy() if sys.argv[1]=='cpar' else train(sys.argv[1])
