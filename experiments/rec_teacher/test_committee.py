"""Correct ties and mixtures, same-side provenance, no query or training jobs."""
import sys
from types import SimpleNamespace
import torch
from common import CYCLE,FIELD_RUN,PREVIOUS,RUN,SIDE,N,BATCHES,K
from committee import (ARMS,ACTIONS,Portfolio,STUDIES,UPDATE,READER,PARENTS,check_parent,
                       combine,outputs)
from stacked import Portfolio as Bank
from choice import Gate
from choice_eval import shared_batch
from choice_jobs import matrix
from test_rec import reject


def exercise(folder,weight):
    torch.manual_seed(37)
    torch.set_num_threads(3)
    assert CYCLE==11 and 'rank-'+SIDE in PREVIOUS and 'rxout-'+SIDE in FIELD_RUN
    assert len(ARMS)==6 and sum(len(rows) for _,_,rows in STUDIES)==12
    n=N[SIDE]
    y=torch.randn(4,n,dtype=torch.complex64)
    z=torch.stack((y,5j*y,y+.5,y+.2,y+1.),1)
    h=torch.randn(4,5,12)
    votes=torch.tensor([[4]*12,[1]*7+[2]*5,[4]*6+[0]*6,[2]*4+[3]*2+[3]*3+[4]*3])
    full,idx,_=combine(z,h,votes)
    assert idx[:,0].tolist()==[4,1,0,3]
    assert idx[:,1].tolist()==[4,1,0,0] and idx[:,2].tolist()==[4,0,0,0]
    assert idx[:,4].tolist()==[5,1,5,5] and idx[:,5].tolist()==[6,1,6,6]
    torch.testing.assert_close(full[0,5],y[0]+1.)
    torch.testing.assert_close(full[2,5],y[2]+.5)
    torch.testing.assert_close(full[2,6],y[2]+.25)
    tied=h[:,:1].expand(-1,5,-1)*torch.arange(1,6)[None,:,None]
    assert combine(z,tied,votes)[1][:,3].tolist()==[4,1,0,2]
    # Raw values must not leak into a continuous increment.
    copy=z.clone()
    copy[:,1]*=300.
    torch.testing.assert_close(combine(copy,h,votes)[0][:,5:],full[:,5:])
    d=dict(run=PREVIOUS,side=SIDE,arm="BCE",actions=ACTIONS,update=str(UPDATE))
    c=dict(run=PREVIOUS,side=SIDE,arm="BCE",reader=READER,parent=str(PARENTS[SIDE]/"final.pt"),
           u_tx_reads=0,query_reads=0)
    cfg=dict(source=c,cycle=10,step=BATCHES[SIDE]*6,query_reads=0)
    check_parent(d,cfg,PREVIOUS,10,"BCE")
    reject(lambda:check_parent(dict(d,side="other"),cfg,PREVIOUS,10,"BCE"))
    reject(lambda:check_parent(d,dict(cfg,source=dict(c,u_tx_reads=1)),PREVIOUS,10,"BCE"))
    reject(lambda:check_parent(d,dict(cfg,cycle=9),PREVIOUS,10,"BCE"))
    sys.path.insert(0,folder)
    from btl1_adaptive import packet
    from pagr_edit_balance import EditBalance,render
    import stable_echo
    stable_echo.bind()
    base=EditBalance("PGT2",n).eval().requires_grad_(False)
    base.load_state_dict(torch.load(weight,weights_only=True,map_location="cpu"),strict=True)
    def guide(x):
        return x.real[:,:K[SIDE]],x.real[:,:64]
    api=SimpleNamespace(gain=SimpleNamespace(packet=packet),render=render,
                        decide=lambda m,x,s:guide(x)[0].argmax(-1))
    bank=Bank.__new__(Bank)
    bank.api,bank.base,bank.guide,bank.update=api,base,guide,lambda p:.03*p[-1]
    port=Portfolio.__new__(Portfolio)
    port.bank,port.base=bank,base
    port.gates=[Gate(k if k in ("PAIR","GUARD","WAVE") else "SOFT") for _,_,keys in STUDIES for k in keys]
    with torch.no_grad():
        rows,acts,_=port(y)
        torch.testing.assert_close(rows[:,0],base(y))
        pred,take=shared_batch(api,[(i,None,lambda v:v) for i in range(3)],port,outputs(),y)
        for j,a in enumerate(ARMS):
            out=port.single(a,y[:1])
            torch.testing.assert_close(out[0],rows[0,acts[0,j]],atol=2.e-4,rtol=2.e-4)
            assert take[0,j+1]==acts[0,j] and pred[0,j+1,0]==guide(out)[0].argmax()
    tasks=list(matrix())
    assert len(tasks)==16 and not any(j[0] in ("fit","cache","cycle") for j in tasks)
    assert all(j[3]==[f"merge-{SIDE}-ALL"] for j in tasks if j[0]=="score")
    print("PASS",SIDE,len(tasks),ARMS)


if __name__=="__main__":
    exercise(*sys.argv[1:])
