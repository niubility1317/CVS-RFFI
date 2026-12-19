"""Cross-fitted source risk scores only. Each head excludes its receiver. No new fit."""
import torch
import json,sys
import reference_trust_run as r
from reference_trust import ARMS,SignedResponse,config,prediction,group,select
from margin_transfer import Response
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
    (x,change,t,_,rx,_),blocks,_=r.old.bank(side)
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
        net=SignedResponse() if config(lead)["split_sign"] else Response()
        net.load_state_dict({n[5:]:v for n,v in state.items() if n.startswith("risk.")},strict=True)
        net.eval().requires_grad_(False).cuda()
        logits=[]
        for sl in ix.split(600):
            p=prediction(net(x[sl],change[sl]),config(lead))
            logits.append(p[rx[sl],torch.arange(len(sl),device=x.device)])
        value,loss,opportunity,fatal=torch.cat(logits).unbind(-1)
        for rule in ["event_utility","penalized","forward_penalized"]:
            score=value if rule=="event_utility" else value-.25*loss
            use=slice(None,None,2) if rule=="forward_penalized" else slice(None)
            s=score[:,use]
            f,h=fix[:,use],harm[:,use]
            effect=base[:,use]
            has=f.any(1)
            exposed=h.any(1)
            amount,chosen=s.max(1)
            hit=effect.gather(1,chosen[:,None]).flatten()
            pass_score=amount>0
            adjusted=s
            if config(lead)["conditional"] and rule!="event_utility":
                adjusted=s.masked_fill(opportunity[:,use]<=fatal[:,use],-torch.inf)
            peak,take=adjusted.max(1)
            attempted=peak>0.
            updated=effect.gather(1,take[:,None]).flatten()
            real_fix=attempted&(updated==1)
            real_harm=attempted&(updated==-1)
            veto=pass_score&~attempted
            replaced=attempted&(take!=chosen)
            ok=hit==1
            injured=hit==-1
            def n(x):
                return int(x.sum())
            # Match every example to its own pool, averaging uniformly across nonzero actions.
            ref=effect.float().mean(1)
            result.append(dict(side=side,group=lead,rule=rule,n=len(ix),possible=n(has),at_risk=n(exposed),
                before_veto=n(pass_score),veto_fixed_lost=n(veto&ok),replaced=n(replaced),switch_net=int((updated[replaced]-hit[replaced]).sum()),
                veto_harm_saved=n(veto&injured),fatal=n(harm.all(1)),
                fatal_protected=n(harm.all(1)&~attempted),take=n(attempted),possible_suppressed=n(has&~attempted),top_is_fix_while_suppressed=n(ok&~attempted),
                selected_fix=n(real_fix),selected_harm=n(real_harm),before_fix=n(ok&pass_score),before_harm=n(injured&pass_score),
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
