import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_uncertainty as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_130.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_dual_covariance_matches_full_solve():
    rng=np.random.default_rng(20)
    a,b,u,v=[rng.normal(size=(n,7)) for n in (3,4,3,4)]
    v[0]=u[0]
    u[1]=0
    tau=.09
    c,volume=m.integrate(a,b,u,v,tau,m.distances(a,b))
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            S=tau*np.eye(7)+np.outer(u[i],u[i])+np.outer(v[j],v[j])
            assert c[i,j]==pytest.approx((x-y)@np.linalg.solve(S,x-y))
            assert volume[i,j]==pytest.approx(np.linalg.slogdet(S/tau)[1])


def test_direction_control_reversibility_and_zero_shift():
    rng=np.random.default_rng(30)
    x=rng.normal(size=(4,2,10))
    y=rng.normal(size=(6,2,10))
    z=m.cost(x,y,.4)
    assert np.all(z[:,:,3]<=z[:,:,2]+1.e-10)
    assert np.all(z[:,:,4]>=z[:,:,3]-1.e-10)
    np.testing.assert_allclose(z,m.cost(y,x,.4).transpose(1,0,2))
    np.testing.assert_allclose(z[:,:,2:],m.cost(x[:,::-1],y,.4)[:,:,2:])
    x[:,1]=x[:,0]
    y[:,1]=y[:,0]
    plain=m.cost(x,y,.4)
    np.testing.assert_allclose(plain,np.broadcast_to(plain[:,:,:1],plain.shape))


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(130)
    support=rng.normal(size=(11,5,p.DEPTH,320)).astype('f')*.02
    for j,width in six.band.branch.w.VIEWS:
        support[:,:,j,width:]=0.
    q=rng.normal(size=(3,p.DEPTH,320)).astype('f')*.02
    native=list(m.blocks(q))
    assert len(native)==len(m.FIELDS)
    for i,d in enumerate(m.WIDTHS):
        np.testing.assert_array_equal(native[i],q[:,[8+i,29+i],:d])
    verifier=m.Bank()
    previous=0
    bank=table=None
    for n in (6,11):
        bank=p.Membership.register(list("abcdefghijk"[previous:n]),list(range(5*previous,5*n)),
            support[previous:n],previous=bank,params=dict(table=rng.normal(size=(4,139))*.01)
            if not previous else None,space=p.SPACE)
        previous=n
        verifier.register(bank)
        f=tmp_path/f"bank-{n}.npz"
        bank.save(f)
        verifier.save(tmp_path/f"rule-{n}.npz")
        verifier=m.Bank.load(tmp_path/f"rule-{n}.npz",f)
        scores=m.margins(bank.gate.x,q,verifier.stages[-1][1])
        s,_,_,z=bank.gate.full(q)
        claims=bank.table(s,z)[:,:,2]
        table=m.combine(table,claims,scores)
        assert table.shape==(3,n,len(m.ARMS))
        for j in (0,n-1):
            obs=verifier.verify_claim(q[1],bank.names[j],space=p.SPACE)
            assert obs["margin"]==pytest.approx(table[1,j,m.ARMS.index(m.PRIMARY)],abs=1.e-7)
    with pytest.raises(ValueError):
        m.Bank.load(tmp_path/"rule-11.npz",tmp_path/"bank-6.npz")
    with pytest.raises(ValueError):
        verifier.verify_claim(q[0],"a",space="old")
