import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_conditional as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_134.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_dual_predictions_match_explicit_slope_and_exclude_claimant():
    rng=np.random.default_rng(19)
    n,k=6,4
    x=rng.normal(size=(n,k,7))
    y=rng.normal(size=(n,k,8))
    t=rng.normal(size=(3,7))
    target=rng.normal(size=(3,8))
    X=x.reshape(-1,7)
    fit=m.Regressors(X@X.T,y.reshape(n*k,2,2,2),k)
    i=2
    other=np.arange(n)!=i
    def primal(a,b,df):
        return np.linalg.solve(a.T@a+np.eye(7)*(a*a).sum()/df,a.T@b)
    def within(z):
        v=z[other]
        return (v-v.mean(1,keepdims=True)).reshape((n-1)*k,-1)
    def between(z):
        v=z[other].mean(1)
        return v-v.mean(0)
    w=primal(within(x),within(y),(n-1)*(k-1))
    b=primal(between(x),between(y),n-2)
    shift=(t-x[i].mean(0))@w
    own=y[i].mean(0)+shift
    bg=y[other].mean((0,1))+(t-x[other].mean((0,1)))@b
    err=fit.errors(t@X.T,target,i)
    np.testing.assert_allclose(err[1],m.sq(target-own))
    np.testing.assert_allclose(err[3],m.sq(target-bg))
    np.testing.assert_allclose(err[4],m.sq(target-y[i].mean(0)+shift/(k-1)))
    y[i]+=1000
    alt=m.Regressors(X@X.T,y.reshape(n*k,2,2,2),k)
    np.testing.assert_allclose(alt.models[i][1],fit.models[i][1])
    np.testing.assert_allclose(alt.errors(t@X.T,target,i)[3],err[3])


def test_physical_pair_permutation_and_cosine_control():
    rng=np.random.default_rng(62)
    x=rng.normal(size=(30,16))
    q=rng.normal(size=(6,5,*m.SHAPE))+1j*rng.normal(size=(6,5,*m.SHAPE))
    gram=x@x.T
    a,_=m.calibrate(gram,q)
    perm=[1,3,4,0,2]
    index=np.arange(30).reshape(6,5)[:,perm].ravel()
    b,_=m.calibrate(gram[np.ix_(index,index)],q[:,perm])
    np.testing.assert_allclose(a,b,rtol=1.e-8,atol=1.e-8)
    from experiments.osr import aligned_bands as old
    previous,_=m.base.calibrate(q,modes=old.MODES,describe=old.representations)
    np.testing.assert_allclose(a[:,0],previous[:,old.MODES.index("contrast")])
    with pytest.raises(ValueError):
        m.calibrate(gram,q[:,:4])


def test_matching_packet_has_predictive_information():
    rng=np.random.default_rng(80)
    n,k=12,5
    x=rng.normal(size=(n*k,4))
    v=rng.normal(size=(4,8))
    Y=(x@v).reshape(n*k,2,2,2)
    fit=m.Regressors(x@x.T,Y,k)
    q=rng.normal(size=(13,4))
    err=fit.errors(q@x.T,q@v,4)
    assert err[1].sum()<err[0].sum()<err[4].sum()
    assert err[3].sum()<err[2].sum()


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(134)
    support=rng.normal(size=(11,5,p.DEPTH,320)).astype('f')*.02
    for j,width in six.band.branch.w.VIEWS:
        support[:,:,j,width:]=0.
    q=rng.normal(size=(3,p.DEPTH,320)).astype('f')*.02
    fields=m.paired(rng.normal(size=(58,2,256)),rng.normal(size=(58,2,256)))
    verifier=m.Bank()
    previous=0
    bank=table=None
    for n in (6,11):
        bank=p.Membership.register(list("abcdefghijk"[previous:n]),list(range(5*previous,5*n)),
            support[previous:n],previous=bank,params=dict(table=rng.normal(size=(4,139))*.01)
            if not previous else None,space=p.SPACE)
        ids=list(range(5*previous,5*n))
        with pytest.raises(ValueError):
            verifier.register(bank,fields[5*previous:5*n],ids[::-1])
        verifier.register(bank,fields[5*previous:5*n],ids)
        previous=n
        f=tmp_path/f"bank-{n}.npz"
        bank.save(f)
        verifier.save(tmp_path/f"rule-{n}.npz")
        with pytest.raises(ValueError):
            m.base.Bank.load(tmp_path/f"rule-{n}.npz",f)
        verifier=m.Bank.load(tmp_path/f"rule-{n}.npz",f)
        scores=verifier.stages[-1][1].margins(q,fields[-3:])
        s,_,_,z=bank.gate.full(q)
        claims=bank.table(s,z)[:,:,2]
        table=m.update(table,claims,scores)
        assert table.shape==(3,n,len(m.ARMS))
        for j in (0,n-1):
            obs=verifier.verify_claim(q[1],fields[-2],bank.names[j],space=p.SPACE)
            assert obs["margin"]==pytest.approx(table[1,j,m.ARMS.index(m.PRIMARY)],abs=1.e-7)
    with pytest.raises(ValueError):
        m.Bank.load(tmp_path/"rule-11.npz",tmp_path/"bank-6.npz")
    with pytest.raises(ValueError):
        verifier.verify_claim(q[0],fields[-3],"a",space="old")
