"""Learn a symmetric relation score on *currently authorized* registration pairs only."""
from dataclasses import dataclass
from time import perf_counter
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from . import budget_temporal as previous,budget_replay as replay,budget_episode as episode
from . import budget_quotient as field,budget_information as info
from .budget_interface import check,STAGES,POSITION,panel,published,original,support

PRIMARY='set_verifier'
ARMS=(PRIMARY,'standalone','no_episode','combined','matched_fifteen',
      'common_ten','identity_logits','named','no_network','field','static','anchor_lr')
VERSION='registration-relation-v1'


class Relation(nn.Module):
    """Two permutation-invariant reductions. No TX or receiver identifier as a feature."""
    def __init__(self,h):
        super().__init__()
        self.phi=nn.Sequential(nn.Linear(h,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU())
        self.read=nn.Sequential(nn.Linear(36,20),nn.SiLU(),nn.Linear(20,12),nn.SiLU())
        self.class_score=nn.Linear(12,1)
        self.member=nn.Sequential(nn.Linear(36,16),nn.SiLU(),nn.Linear(16,1))

    @staticmethod
    def pool(x,dimension):
        mean=x.mean(dimension)
        spread=((x-mean.unsqueeze(dimension)).square().mean(dimension)+1.e-5).sqrt()
        return torch.cat((mean,spread,x.amax(dimension)),dim=-1)

    def features(self,x):
        return self.read(self.pool(self.phi(x),2))

    def forward(self,names):
        z=self.class_score(names).squeeze(-1)
        mass=torch.logsumexp(z,dim=1)-np.log(z.shape[1])
        return mass+self.member(self.pool(names,1)).squeeze(-1),mass,z


def compare(v,h,other,g):
    # Each matrix entry is a function of a single probe and one enrolled packet.
    return np.concatenate((episode.evidence(v,other),field.similarity(h,g)),axis=-1).astype('f')


def masks():
    group=np.arange(20)//5
    return tuple([group!=i for i in range(4)]+[group<2,group>=2])


def omit(names,index):
    cols=torch.arange(names.shape[1],device=names.device)
    return names[cols[None]!=index[:,None]].reshape(len(names),names.shape[1]-1,-1)


def fit(matrix,n,device,steps,seed):
    """Training uses positive and negative galleries of identical size for each probe."""
    require(matrix.shape==(20*n,20*n,16) and np.isfinite(matrix).all(),'Wrong trial dimensions')
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    net=Relation(matrix.shape[-1]).to(device)
    normal=matrix[~np.eye(len(matrix),dtype=bool)]
    mu=normal.mean(0,dtype=float).astype('f')
    sd=normal.std(0,dtype=float).clip(1.e-5).astype('f')
    x=torch.utils.dlpack.from_dlpack(np.ascontiguousarray(np.clip((matrix-mu)/sd,-6.,6.))).to(device)
    x=x.reshape(n*20,n,20,-1)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=steps,eta_min=.0003)
    choices=masks()
    trialsets=[]
    for valid in choices:
        probes=np.flatnonzero(np.tile(~valid,n))
        require((~valid[probes%20]).all(),'Self-support in a verification episode')
        trialsets.append((probes,torch.tensor(np.flatnonzero(valid).tolist(),device=device)))
    losses=[]
    for step in range(steps):
        # Half the updates use an entire held half. Half hold out one of four K5 blocks.
        slot=4+(step//2)%2 if step%2 else (step//2)%4
        probes,take=trialsets[slot]
        pick=rng.choice(probes,size=min(96,len(probes)),replace=False)
        q=torch.tensor(pick.tolist(),device=device)
        y=q//20
        other=(y+torch.tensor(rng.integers(1,n,len(pick)).tolist(),device=device))%n
        vec=net.features(x.index_select(0,q).index_select(2,take))
        known=omit(vec,other)
        unknown=omit(vec,y)
        pairs=torch.cat((known,unknown),dim=0)
        logits,_,_=net(pairs)
        yes,no=logits.chunk(2)
        identification=F.cross_entropy(net.class_score(vec).squeeze(-1),y)
        detected=.5*(F.softplus(-yes).mean()+F.softplus(no).mean())
        ranking=F.softplus(no-yes).mean()
        loss=detected+.25*identification+.25*ranking
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        losses.append(loss.detach())
    trace=torch.stack(losses).cpu().tolist()
    require(len(trace)==steps and np.isfinite(trace).all(),'Nonfinite or incomplete registration')
    return net.eval().requires_grad_(False),mu,sd,trace


@dataclass(frozen=True)
class Detector:
    names: tuple
    ids: tuple
    raw: tuple
    fields: tuple
    mu: np.ndarray
    sd: np.ndarray
    model: Relation

    @classmethod
    def load(cls,path,tx,ids,raw,fields,device):
        with np.load(path,allow_pickle=False) as z:
            require(str(z['version'])==VERSION and tuple(z['names'])==tuple(tx)
                    and tuple(z['ids'])==tuple(ids) and len(ids)==len(raw[0])==len(fields[0])==20*len(tx),
                    'Wrong frame or enrollment')
            model=Relation(len(z['mu']))
            params={key:torch.tensor(z['state_'+key].tolist(),dtype=torch.float32) for key in model.state_dict()}
            model.load_state_dict(params,strict=True)
            return cls(tuple(tx),tuple(ids),raw,fields,z['mu'],z['sd'],model.to(device).eval().requires_grad_(False))

    @torch.inference_mode()
    def estimate(self,v,h):
        x=compare(v,h,self.raw,self.fields)
        # DLPack permits deployments with a NumPy 2 / PyTorch 2.1 binary mismatch.
        a=np.ascontiguousarray(np.clip((x-self.mu)/self.sd,-6.,6.).astype('f'))
        data=torch.utils.dlpack.from_dlpack(a).to(next(self.model.parameters()).device)
        data=data.reshape(len(x),len(self.names),20,-1)
        hidden=self.model.phi(data)
        outputs=[]
        for mask in masks():
            ix=torch.tensor(np.flatnonzero(mask).tolist(),device=data.device)
            rep=self.model.read(self.model.pool(hidden.index_select(2,ix),2))
            val,agreement,_=self.model(rep)
            outputs.append(torch.stack((val,agreement),dim=1))
        out=torch.stack(outputs,dim=1)
        return np.array(np.from_dlpack(out.detach().cpu()),dtype=float)

def register(c,root,src,parent,views,out,states):
    data=None
    field_data=[]
    results=[]
    for delta,(snap,row) in zip(support(root.parent,c),states,strict=True):
        n,sid,tx,ids,y,x=delta
        with np.load(src/f'support-{n-6}.npz',allow_pickle=False) as f:
            require(str(f['sid'])==sid and tuple(f['names'])==snap.names and
                    np.array_equal(f['ids'],ids) and np.array_equal(f['a_observed_iq'],x),
                    'Unexpected enrollment support')
            a,b=({k[2:]:f[k] for k in f if k.startswith(code)} for code in ('a_','b_'))
            b['observed_iq']=a['observed_iq']
        q=views(a,b)
        data=q if data is None else tuple(np.concatenate(v) for v in zip(data,q,strict=True))
        field_data.append(x)
        h=field.measure(np.concatenate(field_data))
        t=perf_counter()
        gram=compare(data,h,data,h)
        net,mu,sd,trace=fit(gram,n,'cuda:0',c['head_steps'],c['head_seed'])
        path=out/f'relation-{n}.npz'
        with path.open('xb') as fp:
            np.savez(fp,version=VERSION,names=snap.names,ids=snap.ids,mu=mu,sd=sd,
                     **{'state_'+k:np.array(np.from_dlpack(v.detach().cpu())) for k,v in net.state_dict().items()})
        model=Detector.load(path,snap.names,snap.ids,data,h,'cuda:0')
        with np.load(parent/f'fields-{n}.npz',allow_pickle=False) as f:
            require(str(f['version'])==field.VERSION and tuple(f['ids'])==snap.ids and
                    tuple(f['names'])==snap.names and str(f['sid'])==sid,'Wrong physical calibration')
            params=tuple(f[f'w{i}'] for i in range(7))
        row.update(detector_fit_s=perf_counter()-t,model_params=sum(v.numel() for v in net.parameters()),
                   loss_start=float(np.mean(trace[:8])),loss_end=float(np.mean(trace[-8:])),steps=len(trace))
        row['detector_bytes']+=path.stat().st_size
        results.append((model,params))
        print('RELATION_FROZEN',n,row['model_params'],row['detector_fit_s'],row['loss_end'],flush=True)
    return results


def combine(history,table,ep,correction,z,p,a,base):
    aggregate=.5*(z[:,:4,0].mean(1)+z[:,4:,0].mean(1))
    agreement=.5*(z[:,:4,1].mean(1)+z[:,4:,1].mean(1))
    net=np.tanh(.5*aggregate)
    old=np.tanh(.5*ep)
    physical=np.tanh(.5*correction)
    shift=np.column_stack((old+net,net,old+physical+net,old+np.tanh(.5*z[:,:4,0].mean(1)),
               old+np.tanh(.5*z[:,4:,0].mean(1)),old+np.tanh(.5*agreement),old,old+physical))
    now=previous.lower(table.sum(3))[:,:,None]+shift[:,None,:]
    if history is not None:
        now[:,:history.shape[1]]=np.minimum(now[:,:history.shape[1]],history)
    top=now.max(1)
    val=np.column_stack((top[:,0],aggregate,top[:,1],top[:,2],
          top[:,3:6],now[np.arange(len(p)),p,0],top[:,6:],base,top[:,0]))
    require(val.shape==(len(a),len(ARMS)) and np.isfinite(val).all(),'Unstable relation readout')
    return now,val


def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_set_model' and
            (c['head_steps'],c['head_seed'])==(160,2026123017),'Changed registration budget')
    d,paths=previous.frozen(root,c)
    src=replay.reference_state(c,root)
    _,parent=info.load_inputs(root,c)
    api=published(rt['project'],c,'scalr_pooled_run')
    replay.device(c,rt,api)
    views=api.protected.views
    out=root/path
    out.mkdir()
    states=previous.enroll(root,c,out,paths)
    models=register(c,root,src,parent,views,out,states)
    print('SET_MODEL_COMPLETE',flush=True)
    keys,pair=replay.observations(root,src,states[-1][0].ids)
    raw=views(*pair)
    signal=field.measure(pair[0]['observed_iq'])
    history=None
    for data,(model,params) in zip(previous.inputs(root,c,states,d,paths),models,strict=True):
        stage,row,ids,table,p,a,base,ep=data
        require(np.array_equal(keys,ids),'Wrong blind view mapping')
        def sample(part):
            v=tuple(x[part] for x in raw)
            h=tuple(x[part] for x in signal)
            return model.estimate(v,h),field.estimated(h,model.fields,table[part],params)[:,0]
        t=perf_counter()
        first=sample(slice(0,1))
        mid=perf_counter()
        items=[sample(slice(i,i+64)) for i in range(0,len(keys),64)]
        z,corr=[np.concatenate(x) for x in zip(*items,strict=True)]
        require(np.allclose(first[0],z[:1],atol=1.e-4,rtol=1.e-5) and
                np.allclose(first[1],corr[:1],atol=1.e-6,rtol=1.e-6),'Cross-packet dependence')
        history,ans=combine(history,table,ep,corr,z,p,a,base)
        row.update(B1_detector_s=mid-t,detector_s=perf_counter()-mid)
        with (out/f"pred-{row['n']}.npz").open('xb') as f:
            np.savez(f,ids=ids,names=stage.names,sid=row['sid'],support_ids=stage.ids,
                     arms=ARMS,pred=p,anchor=a,scores=ans,per_name=history[:,:,0],relation=z)
        print('PREDICTED',row['n'],row['detector_s'],flush=True)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,packets=len(ids),
          stages=[r for _,r in states],upstream=panel(c),base=c['block_run'],
          peak_mib=torch.cuda.max_memory_reserved()/2**20))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
