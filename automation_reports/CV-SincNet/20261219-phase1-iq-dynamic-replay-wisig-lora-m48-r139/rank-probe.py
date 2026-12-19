"""Cross-fitted source risk scores only. Each head excludes its receiver. No new fit."""
import torch
import json,sys
import dynamic_replay_run as r
from dynamic_replay import ARMS,config
from dynamic_replay import Response,prediction
from fit import policy
b=r.b


def rank_area(x,y):
    v=torch.cat([x,y])
    _,inv,counts=v.unique(sorted=True,return_inverse=True,return_counts=True)
    n,m=len(x),len(y)
    avg=counts.cumsum(0).double()-(counts-1).double()/2.
    return float((avg[inv[:n]].sum()-n*(n+1)/2)/(n*m))


@torch.no_grad()
def analyze(side):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    (x,change,t,level,rx,_),blocks,_=r.measured(side)
    ix=torch.cat(blocks[:2]).cuda()
    actual=t[ix,:,0].long()
    fix=actual==1
    harm=actual==2
    assert not (fix.any(1)&harm.any(1)).any()
    base=fix.long()-harm.long()
    result=[]
    for lead in ARMS[::4]:
        path=b.RUNS/r.RUN/side/lead
        meta=b.read(path/"frozen.json")
        assert all(meta[k]==v for k,v in r.metadata(side,lead).items())
        state=torch.load(path/"final.pt",map_location="cpu",weights_only=True)
        net=Response()
        net.load_state_dict({n[5:]:v for n,v in state.items() if n.startswith("risk.")},strict=True)
        net.eval().requires_grad_(False).cuda()
        logits=[]
        joint=[]
        estimated=[]
        for sl in ix.split(600):
            out=net(x[sl],change[sl])
            p=prediction(out,config(lead))
            held=(rx[sl],torch.arange(len(sl),device=x.device))
            logits.append(p[held])
            joint.append(out[-1][held])
            estimated.append(out[-2][held])
        value,loss,opportunity,fatal=torch.cat(logits).unbind(-1)
        wins=torch.cat(joint)
        noise=torch.cat(estimated)
        i,j=torch.triu_indices(7,7,offset=1,device=x.device)
        levels=torch.cat((base.new_zeros(len(base),1),base),1)
        order=levels[:,i]-levels[:,j]
        better=wins[:,i,j]-wins[:,j,i]
        right=(order*better)>0
        defined=order!=0
        assert torch.equal(rx[ix[:21600]],rx[ix[21600:]])
        target=base.view(2,21600,6)
        flip=target[0]*target[1]<0
        odds=(wins[:,1:,0].clamp_min(1.e-9).log()-wins[:,0,1:].clamp_min(1.e-9).log()).view(2,21600,6)
        signed=target[0]*(odds[0]-odds[1])
        budget=value-.25*loss
        veto=opportunity[:,0]>fatal[:,0]
        yes=(budget>0)&veto[:,None]
        supported=yes.view(2,21600,6)
        good=torch.where(target[0]>0,supported[0],supported[1])
        bad=torch.where(target[0]>0,supported[1],supported[0])
        def count(t):
            return int(t.sum())
        report=dict(conflicts=count(defined[:,i>0]),order_correct=count(right[:,i>0]),
           fixed_vs_keep=count(defined[:,i==0]),anchor_order_correct=count(right[:,i==0]),
           pairs_reversed=count(flip),reversed_correct=count((signed>0)&flip),
           reversed_both_pass=count(good&bad&flip),reversed_good_only=count(good&~bad&flip),
           reversed_bad_only=count(~good&bad&flip),reversed_both_skip=count(~good&~bad&flip),
           noise_mae=float((noise-level[ix]).abs().mean()),
           noise_delta_mae=float(((noise[:21600]-noise[21600:])-(level[ix[:21600]]-level[ix[21600:]])).abs().mean()))
        assert report['pairs_reversed']==[280,1620][int(side=='lora')]
        for rule in ["event_utility","penalized","detail_penalized"]:
            score=value if rule=="event_utility" else value-.25*loss
            use=slice(1,None) if rule=="detail_penalized" else slice(None)
            s=score[:,use]
            f,h=fix[:,use],harm[:,use]
            effect=base[:,use]
            has=f.any(1)
            exposed=h.any(1)
            amount,chosen=s.max(1)
            hit=effect.gather(1,chosen[:,None]).flatten()
            pass_score=amount>0
            attempted=pass_score.clone()
            if rule!="event_utility":
                attempted=attempted&(opportunity[:,0]>fatal[:,0])
            ok=hit==1
            injured=hit==-1
            def n(x):
                return int(x.sum())
            # Match every example to its own pool, averaging uniformly across nonzero actions.
            ref=effect.float().mean(1)
            result.append(dict(side=side,group=lead,rule=rule,**report,n=len(ix),possible=n(has),at_risk=n(exposed),
                before_veto=n(pass_score),veto_fixed_lost=n(pass_score&~attempted&ok),
                veto_harm_saved=n(pass_score&~attempted&injured),fatal=n(h.all(1)),
                fatal_protected=n(h.all(1)&~attempted),take=n(attempted),possible_suppressed=n(has&~attempted),top_is_fix_while_suppressed=n(ok&~attempted),
                selected_fix=n(ok&attempted),selected_harm=n(injured&attempted),
                forced_fix=n(ok),forced_harm=n(injured),forced_net=int(hit.sum()),
                uniform_fix=float(f.float().mean(1).sum()),uniform_harm=float(h.float().mean(1).sum()),
                uniform_net=float(ref.sum()),uniform_net_on_taken=float(ref[attempted].sum()),
                available_vs_vulnerable_auc=rank_area(amount[has],amount[exposed]),
                correct_vs_harmful_auc=rank_area(s[f],s[h]),
                mean_fix_score=float(s[f].mean()),mean_harm_score=float(s[h].mean())))
    print(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    policy()
    analyze(sys.argv[1])
