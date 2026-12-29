from pathlib import Path
import json
import numpy as np
import pytest
from scipy.stats import multivariate_t,multivariate_normal
from experiments.osr import aligned_oscillator as runner,oscillator_verifier as m
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pre_registered_unbound_scores(tmp_path):
    cfg=json.loads(Path("configs/osr_aligned_183.json").read_text())
    check_config(cfg)
    assert scheme(cfg) is runner and runner.PRIMARY=="locked_clock_extra"
    assert len(runner.ARMS)==len(set(runner.ARMS))==208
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


def waveform(cfo,sfo,seed=183):
    rng=np.random.default_rng(seed)
    t=np.arange(256)/20.
    a=(rng.normal(size=(len(cfo),12))+1j*rng.normal(size=(len(cfo),12)))
    phase=2.*np.pi*t[:,None]*m.TONES
    z=(a[:,None,:]*np.exp(1j*phase*(1.+sfo[:,None,None]*1.e-6))).sum(-1)
    z*=np.exp(1j*cfo[:,None]*t/m.RAD_TO_PPM[0])
    return np.stack((z.real,z.imag),axis=1)


def test_signed_clock_offsets_phase_gain_and_batch_independence():
    c=np.array([-12.,-1.,0.,1.,12.])
    s=np.array([33.,-25.,0.,11.,-37.])
    iq=waveform(c,s)
    v,e=m.measure(iq)
    np.testing.assert_allclose(v[:,0],c,atol=.001)
    np.testing.assert_allclose(v[:,1],s,atol=.015)
    z=(iq[:,0]+1j*iq[:,1])*(1.34+.72j)
    vx,ex=m.measure(np.stack((z.real,z.imag),axis=1))
    np.testing.assert_allclose(vx,v,atol=1.e-8)
    np.testing.assert_allclose(ex,e,atol=1.e-8)
    np.testing.assert_allclose(m.measure(iq[1:2])[0][0],v[1],atol=1.e-8)
    assert np.linalg.eigvalsh(e).min()>-1.e-9
    with pytest.raises(ValueError):
        m.measure(np.zeros_like(iq))
    with pytest.raises(ValueError):
        m.measure(np.ones_like(iq))


def test_gaussian_and_student_predictive_contrasts():
    rng=np.random.default_rng(183)
    x=rng.normal(size=(6,5,2))+rng.normal(size=(6,1,2))*2.
    e=np.broadcast_to(np.array([[.1,.03],[.03,.4]]),(6,5,2,2))
    model,_=m.calibrate(x,e)
    mean,between,residual,_,(pred,cov),_=model
    obs=np.array([1.3,-.9])
    noise=residual+e[0,0]
    s=m.scores(model,obs[None],e[0,:1])[0]
    for j in range(6):
        for key,ix in ((0,[0]),(1,[1]),(2,[0,1])):
            def density(mu,C):
                S=(C+noise)[np.ix_(ix,ix)]
                return np.asarray([multivariate_t.logpdf(obs[ix],mu[ix],S/2.,df=4),
                                   multivariate_normal.logpdf(obs[ix],mu[ix],S)])
            d=density(pred[j],cov[j])-density(mean,between)
            assert d[0]==pytest.approx(s[j,key])
            if key==0:
                first=d[1]
        assert d[1]-first==pytest.approx(s[j,8])
        assert s[j,3]==pytest.approx(s[j,2]-s[j,0])


def test_support_only_reload_prefix_and_single_record(tmp_path):
    rng=np.random.default_rng(183)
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
            assert single["margin"]==pytest.approx(full[-1,j,runner.COLUMNS.index("locked_clock_"+method)],abs=1.e-9)
    with pytest.raises(ValueError):
        saved.verify(iq[-1],"a",.1,space="another")
    with pytest.raises(ValueError):
        saved.verify(iq[-1],"q",.1,space="s")
