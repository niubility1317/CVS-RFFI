"""Post-score diagnostic only. Fixed R142 weights, same-side R141 training draws, no fits or queries."""
import json,sys,torch
import margin_components_run as r
import margin_components as m
from fit import policy,load
b=r.b


@torch.no_grad()
def evaluate(side,index):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    lead=m.ARMS[5*index]
    root=b.RUNS/r.RUN/side/lead
    meta=b.read(root/"frozen.json")
    assert all(meta[field]==v for field,v in r.metadata(side,lead).items())
    net=load(root/"final.pt",m.Recovery(lead,b.N[side])).eval().requires_grad_(False).editor.cuda()
    ref,_,project=b.get_reader(side)
    guard=r.FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=r.FrozenReadout(side,ref)
    width=24 if side=="lora" else 128
    values=[]
    for shard in range(r.SHARDS):
        bank=r.load_source(side,shard)
        x,teacher,*_=bank['clean']
        y,a,prior,_=bank['epochs'][0]
        reliable=bank['confidence'][0]
        assert reliable.shape==(2700,)
        for start in range(0,2700,width):
            j=torch.arange(start,min(start+width,2700))
            obs,anchor,old=y[0,j].cuda(),a[0,j].cuda(),prior[0,j].cuda()
            env=bank['ids'][j,3].cuda()
            teacher_conf,target=teacher[j//18].cuda().softmax(1).max(1)
            source=old.argmax(1)
            trust=teacher_conf.square()*(.15+.85*reliable[j].cuda())*reliable[j].cuda()
            edits,ctrl,*_=net(obs,anchor)
            v=torch.cat((edits,edits.sum(1,keepdim=True)),1)
            candidate=anchor[:,None]+v
            actions=reader(project(candidate.flatten(0,1)))[0].reshape(len(old),3,-1)
            match=(source==target)[:,None]
            agree=actions.argmax(2)==target[:,None]
            fix=agree&~match
            hurt=~agree&match
            soft=r.support(actions,target[:,None])-r.support(old,target)[:,None]
            naive=.5*(soft+fix.float()-hurt.float())
            discount=trust[:,None]*naive
            cost=(1.-trust[:,None])*(r.support(old,source)[:,None]-r.support(actions,source[:,None])).relu()
            gated=discount-cost
            truth=gated if index>=3 else naive
            _,win,loss=ctrl.softmax(-1).unbind(-1)
            signed=win-loss
            weights=m.coefficients(ctrl)[:,[1,2,0]]
            def attr(t):
                return t[:,:2]+.5*(t[:,2:]-t[:,:2].sum(1,keepdim=True))
            def all_terms(t):
                return torch.cat((attr(t),t[:,2:]),1)
            cols=dict(base=match,scene=env[:,None],trust=trust[:,None],fix=fix,hurt=hurt,
                      naive=naive,discount=discount,cost=cost,gated=gated,actual=truth,
                      predicted=signed,naive_marginal=all_terms(naive),trained_marginal=all_terms(truth),
                      predicted_marginal=all_terms(signed),retained=weights,
                      active=weights>0,fix_nonpositive=fix&(gated<=0),
                      fix_kept=fix&(weights>0),hurt_kept=hurt&(weights>0),
                      naive_pos=naive>0,gated_pos=gated>0,
                      predicted_pos=signed>0,suppressed=(naive>0)&(gated<=0),
                      penalized_fix=fix&(cost>0),missed_gain=(naive>0)&(weights==0))
            values.append(torch.stack([t.expand(-1,3) for t in cols.values()],2).cpu())
    reader.close()
    guard.end_reader(ref)
    grid=torch.cat(values).double()
    assert len(grid)==21600 and torch.isfinite(grid).all()
    rows=[]
    for i,action in enumerate(('spectral','local','sum')):
        data=dict(zip(cols,grid[:,i].T,strict=True))
        base=data['base'].bool()
        env=data['scene'].long()
        for group,mask in (('six',base|~base),('prior_hit',base),('prior_miss',~base),('low_sub',env==2),('low_urban',env==5)):
            n=int(mask.sum())
            row=dict(side=side,lead=lead,action=action,group=group,n=n)
            for f,t in data.items():
                if f in ('scene','base'):continue
                if f in ('trust','naive','discount','cost','gated','actual','predicted','naive_marginal','trained_marginal','predicted_marginal','retained'):
                    row[f]=float(t[mask].mean())
                else:
                    row[f]=int(t[mask].sum())
            assert n and abs(row['discount']-row['cost']-row['gated'])<.000001
            rows.append(row)
    print(json.dumps(rows,allow_nan=False))


if __name__=="__main__":
    policy()
    evaluate(sys.argv[1],int(sys.argv[2]))
