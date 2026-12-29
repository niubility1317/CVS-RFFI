from pathlib import Path
import json
import numpy as np
import pytest
from experiments.osr import aligned_carrier as runner,carrier_verifier as m
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pre_registered_unbound_scores(tmp_path):
    cfg=json.loads(Path("configs/osr_aligned_184.json").read_text())
    check_config(cfg)
    assert scheme(cfg) is runner and runner.PRIMARY=="locked_frequency_bounded"
    assert len(runner.ARMS)==len(set(runner.ARMS))==240
    for k in ("score_ref","pagr_ref","dura_ref","dura_plane","scope","recovery_run",
              "input_path","classifier_ref","aligned_run","r88_commit","splits"):
        with pytest.raises(ValueError):
            check_config(dict(cfg,**{k:"other"}))
    file=tmp_path/"blind.npz"
    ids=np.array(["q1","q2"])
    names=("a","b","c")
    data=dict(ids=ids,names=names,split="s",scores=np.zeros((2,3,len(runner.prev.ARMS))),
              arms=runner.prev.ARMS,space=runner.prev.SPACE)
    np.savez(file,**data)
    left,right=runner.unbound(file,ids,names,"s")
    assert left.shape==right.shape==(2,3,len(runner.CONTROL))
    for other in (dict(y=ids),dict(truth=ids),dict(ids=ids[::-1]),dict(names=names[::-1]),
                  dict(space="other"),dict(arms=runner.ARMS),dict(scores=data["scores"][:1])):
        np.savez(file,**dict(data,**other))
        with pytest.raises(ValueError):
            runner.unbound(file,ids,names,"s")


def test_leave_one_does_not_use_held_value():
    rng=np.random.default_rng(184)
    x=rng.normal(size=(6,5))
    e=rng.exponential(size=(6,5))
    a=np.array([.15,2.])
    d,v=m.held(x,e,a)
    for f in range(5):
        r=.15+2.*np.delete(e,f,axis=1)
        center=np.average(np.delete(x,f,axis=1),weights=1./r,axis=1)
        np.testing.assert_allclose(x[:,f]-d[:,f],center)
        np.testing.assert_allclose(v[:,f],.15+2.*e[:,f]+1./(1./r).sum(1))
    params,_,stats=m.fit_noise(x,e)
    assert np.all(params>0) and stats['after']<=stats['before']


def test_discount_preserves_negative_and_attenuates_duplicates():
    z=np.array([[2.,2.,2.],[-6.,.4,2.],[0.,1.,-4.]])
    s=m.discount(z)
    np.testing.assert_allclose(s[0],np.full(3,2./3.))
    np.testing.assert_allclose(s[z<0],z[z<0])
    np.testing.assert_allclose(s[2],m.discount(z[2:3])[0])
    np.testing.assert_allclose(m.discount(z[:,::-1])[:,::-1],s)
    assert (s<=z).all()


def test_posterior_against_student_reference():
    from scipy.stats import t
    rng=np.random.default_rng(184)
    x=rng.normal(size=(6,5))+np.arange(6)[:,None]
    e=rng.exponential(size=(6,5))
    model=m.posterior(x,e,np.array([.5,.2]))
    mu,b,a,c,_=model
    q=np.array([2.,-2.,4.])
    err=np.array([.7,.8,.9])
    L,_,p=m.predictive(model,q,err)
    for i in range(len(q)):
        s=.5+.2*err[i]
        target=t.logpdf(q[i],4,loc=a,scale=np.sqrt((s+c)/2))
        alt=t.logpdf(q[i],4,loc=mu,scale=np.sqrt((s+b)/2))
        np.testing.assert_allclose(L[i],target-alt)
        np.testing.assert_allclose(p[i],2*t.sf(abs(q[i]-a),4,scale=np.sqrt((s+c)/2)))


def test_support_only_reload_prefix_and_single_record(tmp_path):
    rng=np.random.default_rng(184)
    iq=rng.normal(size=(57,2,256))
    names=tuple("abcdefghijk")
    ids=tuple(range(55))
    state=m.Bank()
    state.register(iq[:30],names[:6],ids[:30],space="s")
    one=tmp_path/"six.npz"
    state.save(one)
    with pytest.raises(ValueError):
        state.register(iq[30:55],names[6:],ids[:25],space="s")
    assert state.names==names[:6]
    state.register(iq[30:55],names[6:],ids[30:],space="s")
    two=tmp_path/"eleven.npz"
    state.save(two)
    with pytest.raises(ValueError):
        m.Bank.load(one,names,ids,space="s")
    with pytest.raises(ValueError):
        m.Bank.load(two,names,ids,space="other")
    saved=m.Bank.load(two,names,ids,space="s")
    result=m.scores(saved.model,*m.measure(iq[-2:]))
    base=rng.normal(size=(2,11,len(runner.CONTROL)))
    full=runner.fuse(base,result)
    for name in (names[0],names[-1]):
        j=names.index(name)
        for method in m.METHODS:
            single=saved.verify(iq[-1],name,base[-1,j,runner.CONTROL.index('locked_clipped')],space="s",method=method)
            assert single["margin"]==pytest.approx(full[-1,j,runner.COLUMNS.index("locked_frequency_"+method)],abs=1.e-9)
    with pytest.raises(ValueError):
        saved.verify(iq[-1],"a",.1,space="another")
    with pytest.raises(ValueError):
        saved.verify(iq[-1],"q",.1,space="s")
