"""Protocol negatives and real PGT2 IQ with a synthetic reader, without target data."""
import sys
from types import SimpleNamespace
import torch
from common import BATCHES,N,K,SEEDS,SIDE,INHERITED_RUN,PROJECT,source
from choice import (A,ARMS,D,PARENTS,READER,Gate,Portfolio,provenance,readout_features,
                    select,targets)
from choice_eval import shared_batch
from choice_fit import optimize,optimizer
from choice_validate import choose
from dispatch import jobs
from test_rec import reject


def exercise(model_dir,weight):
    torch.manual_seed(15)
    torch.set_num_threads(2)
    sys.path.insert(0,model_dir)
    from pagr_edit_balance import EditBalance,render
    from btl1_adaptive import packet
    import stable_echo
    stable_echo.bind()
    other="wisig" if SIDE=="lora" else "lora"
    reject(lambda:source(other,"ALL"))
    bank=PROJECT/"runs"/f"20261228-phase1-pagr-response-{SIDE}-m6-r01"/"cycle3"/SIDE
    cfg=dict(run=INHERITED_RUN,side=SIDE,arm="ALL",bank=str(bank),parent=str(PARENTS[SIDE]/"final.pt"),
             reader=READER,cycle=3,query_reads=0,u_tx_reads=0)
    state=dict(source=cfg,step=6*BATCHES[SIDE],cycle=3,query_reads=0)
    provenance(state)
    for changes in (dict(side=other),dict(bank=str(bank.parent/other)),dict(u_tx_reads=1),
                    dict(query_reads=1),dict(arm="GAIN"),dict(reader=0)):
        reject(lambda:provenance(dict(state,source=dict(cfg,**changes))))
    matrix=list(jobs())
    deps={"-".join(t[:3]):t[3] for t in matrix}
    assert len(deps)==23 and {k[2] for k in matrix if k[0]=="score"}==set(ARMS)
    assert all(k[3]==[f"merge-{SIDE}-ALL"] for k in matrix if k[0]=="score")
    assert len(deps[f"merge-{SIDE}-ALL"])==7 and len(deps[f"fit-{SIDE}-GATES"])==6
    base=EditBalance("PGT2",N[SIDE]).eval().requires_grad_(False)
    base.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True)
    def proxy(z):
        return z.real[:,:K[SIDE]],z.real[:,:20]
    api=SimpleNamespace(gain=SimpleNamespace(packet=packet),render=render,
                        decide=lambda m,x,s:proxy(x)[0].argmax(1))
    port=Portfolio.__new__(Portfolio)
    port.api,port.guide,port.base,port.update=api,proxy,base,base
    y=torch.randn(20,N[SIDE],dtype=torch.complex64)
    z,x,p=port(y)
    assert x.shape==(20,A,D) and torch.isfinite(x).all()
    torch.testing.assert_close(z[:,0],base(y))
    tx=torch.tensor([1,-1,-1,4,-1])
    rx=torch.arange(5)
    aux,weights,groups=targets(p,tx,rx)
    assert torch.equal(aux[:4,:,0],(p[:4].argmax(-1)==1).float())
    assert torch.equal(aux[4:8,:,0],p[4,1][p[4:8].argmax(-1)])
    assert (aux[:,:,1:3].sum(-1)<=1.000001).all()
    h=z.real[:,:,:12]
    torch.testing.assert_close(readout_features(p,h),readout_features(p.flip(-1),h))
    gates={a:Gate(a) for a in ARMS}
    assert torch.isfinite(optimize(gates,optimizer(gates),(x,aux,weights,groups))).all()
    # A held-out group's features may not affect that gate, even with clipping.
    import copy
    g1=copy.deepcopy(gates["FOLD"])
    g2=copy.deepcopy(g1)
    for g,scale in ((g1,1.),(g2,1.e4)):
        data=x.clone()
        data[groups==0]*=scale
        single={"FOLD":g}
        optimize(single,optimizer(single),(data,aux,weights,groups))
    assert all(torch.equal(a,b) for a,b in zip(g1.nets[0].parameters(),g2.nets[0].parameters()))
    models=[(s,None,lambda v:v) for s in SEEDS]
    pred,actions=shared_batch(api,models,port,gates,y)
    assert pred.shape==(20,7,3)
    for j,g in enumerate(gates.values(),1):
        assert torch.equal(g(x[:1],p[:1]),actions[:1,j])
        wave=select(z,actions[:,j])
        assert torch.equal(pred[:,j,0],proxy(wave)[0].argmax(-1))
        if g.paired:
            assert not g(x,p[:,:1].expand_as(p)).any()
    fallback={a:dict(six=.02,clean=-.006,worst_rx=0.,open=0.) for a in ARMS}
    assert choose(fallback)=="PARENT"
    fallback["PAIR"]["clean"]=-.005
    assert choose(fallback)=="PAIR"
    print("PASS",SIDE,len(matrix),list(gates),x.shape)


if __name__=="__main__":
    exercise(*sys.argv[1:])
