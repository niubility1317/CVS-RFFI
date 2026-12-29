import numpy as np
import pytest
import torch
from experiments.osr.rffi_ground import pseudo_loss, draw_batches, cpar_step, read
from experiments.osr.rffi_models import CPAR, jr_models
from experiments.osr.rffi_ho import cis, clusters, svib, HoRFFI, knn
from experiments.osr.rffi_transfer import register, representations, decide
from experiments.osr.rffi_compare import check_query
from experiments.osr.predict import check

torch.set_num_threads(2)
cfg = read('configs/rffi_ground.json')


def test_no_query_fit_and_alignment():
    with pytest.raises(ValueError):
        check_query(dict(ids=np.arange(1728),iq=np.zeros((1728,2,256)),role='known'),[])
    m = dict(protocol_schema='p2_min_v1',phase2_data_status='VALIDATED_ONCE',capsule_id=cfg['capsule'],
             split_ids=cfg['splits'],receiver=cfg['receiver'],k=5,single_leo_observation=True,
             clean_source_runtime_access=False,query_fit_access=False,query_decision_policy='per_sample_all_registered_classes')
    with pytest.raises(ValueError):
        check(m,cfg)
    check(dict(m,alignment=dict(version='wisig-24-same-prefix-v2',common_delay=24,upstream_removed=0,
                                window=[24,280],fs_hz=25000000)),cfg)


def test_shared_pl_and_native_durations():
    seen=[]
    for row in ['cpar','ho','jr']:
        all_u=[]
        step=0
        for epoch,rows in draw_batches(42,dict(cfg[row],max_epochs=10),401):
            if row!='cpar' or epoch<4:
                assert np.array_equal(np.sort(np.concatenate([x for x,_ in rows])),np.arange(6300))
            for x,u in rows:
                step+=1
                if row=='cpar':
                    assert np.array_equal(x//1050,np.arange(6).repeat(5))
                assert (u is None)==(step<=400)
                if u is not None:
                    assert len(u)==2*len(x)
                    all_u.extend(u)
        assert step==(800 if row=='cpar' else 1970)
        assert len(set(all_u))==(24000 if row=='cpar' else 56700)
        seen.append(all_u[:24000])
    assert seen[0]==seen[1]==seen[2]


def test_threshold_not_disabled():
    class Model(torch.nn.Module):
        def forward(self,x):
            return None,x,None
    x = torch.tensor([[5.,0.,0.,0.,0.,0.],[4.,0.,0.,0.,0.,0.]],requires_grad=True)
    loss,hist,_ = pseudo_loss('ho',(Model(),),x,None,.95)
    loss.backward()
    assert hist.tolist()==[1,0,0,0,0,0] and x.grad[0].abs().sum()>0 and x.grad[1].abs().sum()==0


def test_cis_clusters_and_knn():
    x=torch.randn(8,2,256)
    assert cis(x).shape==(8,1,16,10)
    torch.testing.assert_close(cis(2*x),cis(x))
    raw=np.array([0.,.1,.2,10.,10.1,10.2,80.])
    labels,noise,groups=clusters(abs(raw[:,None]-raw[None]),3,.7)
    assert groups==2 and noise==1 and labels[0]==labels[2]!=labels[3]
    bank=torch.eye(6).unsqueeze(1).expand(-1,5,-1)
    pred,dist=knn(torch.eye(6),bank,5)
    assert torch.equal(pred,torch.arange(6)) and dist.max()==0
    m=HoRFFI()
    z,h,lv=m(torch.randn(30,2,256),True)
    loss,*_=svib(z,lv,cfg['ho'],np.random.default_rng(42))
    (loss+h.mean()).backward()
    assert torch.isfinite(m.mu.weight.grad).all()


@pytest.mark.parametrize('row',['ho','cpar','jr'])
def test_blind_models(row):
    torch.manual_seed(0)
    nets={'ho':lambda:(HoRFFI(),),'cpar':lambda:(CPAR(),),'jr':lambda:jr_models(6,'cpu')}[row]()
    x=torch.randn(30,2,256)
    if row=='cpar':
        ce,s,_,p=cpar_step(nets[0],x,x,cfg['cpar'])
        (ce+s).backward()
    else:
        p=None
    db=torch.randn(6,1,96,52) if row=='jr' else None
    pl,_,_=pseudo_loss(row,nets,x[:4],p,0. if row=='jr' else .95,db)
    pl.backward()
    if row=='jr':
        assert nets[1][0].weight.grad is not None and torch.isfinite(nets[1][0].weight.grad).all()
    for net in nets:
        net.eval()
    with torch.no_grad():
        state=register(row,nets,x,6,cfg)
        z,t=representations(row,nets,x[:2])
        values=decide(row,nets,state,z,t,torch.tensor([0,1]),6)
        assert all(p.shape==s.shape==(2,) and torch.isfinite(s).all() for p,s in values.values())
