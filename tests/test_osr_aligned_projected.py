import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_projected as runner, projected_verifier as m, six_response as six
from experiments.osr import aligned_pagr as frontend
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_only_aligned_pgt2_development_and_no_dura_cache():
    c=json.loads(Path("configs/osr_aligned_170.json").read_text())
    check_config(c)
    assert scheme(c) is runner and m.PRIMARY=="either_radial"
    for key in ("dura_ref","dura_plane","pagr_ref","scope","recipe","recovery","recovery_run","recovery_code","member_ref",
                "classifier_ref","aligned_run","splits","evidence_ref","reference_run",
                "input_path","axis_ref","pair_seed","r88_commit","source_bank"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_radial_matches_numerical_integral_in_contrast_dimension():
    from scipy.integrate import quad
    from scipy.stats import chi
    mymodel=runner.core
    for m in (5,6,10,15,25,26):
        s2=3.5
        _,u,_=mymodel.centered_unit(np.eye(m)[:1])
        for v in (u,-u):
            observed=mymodel.radial(v,s2)[0]
            for k in (0,1):
                def density(r):
                    return np.exp(np.sqrt(s2)*r*v[0,k]-.5*s2*(1.-1./m))*chi.pdf(r,m-1)
                exact=quad(density,0.,32.,epsabs=1.e-13)[0]
                assert observed[k]==pytest.approx(np.log(exact),abs=1.e-8)


def test_invariance_batch_independence_and_constant_packet():
    rng=np.random.default_rng(170)
    lr=rng.normal(size=(67,11))
    x=m.descriptors(lr,6,3.)
    y=m.descriptors(lr*rng.uniform(.1,5.,size=(67,1))+rng.normal(size=(67,1)),6,3.)
    for k in ("gallery_claim","rest_radial","gallery_new","rest_fixed_radius","rest_reverse"):
        j=m.AUX.index(k)
        np.testing.assert_allclose(x[:,:,j],y[:,:,j],atol=1.e-11)
    np.testing.assert_allclose(x[-1:],m.descriptors(lr[-1:],6,3.),atol=1.e-10)
    z=m.descriptors(np.full((3,11),.1),6,3.)
    np.testing.assert_allclose(z[:,:,[0,2,4,6]],0.,atol=1.e-12)
    with pytest.raises(ValueError):
        m.descriptors(lr,6,-1.)


def test_old_and_new_claims_and_distinct_reopening_routes():
    rng=np.random.default_rng(170)
    lr=rng.normal(size=(3,11))
    x=m.descriptors(lr,6,3.4)
    for j in (0,5):
        rest=np.delete(lr,j,axis=1)
        _,unit,_=m.centered_unit(rest)
        v=m.radial(unit,3.4)
        np.testing.assert_allclose(x[:,j,1],v[:,5:].max(1)-np.log(10.))
        np.testing.assert_allclose(x[:,j,2],np.log(np.exp(v).mean(1)))
    aux=np.zeros_like(x)
    aux[:,:,1]=-1.
    aux[0,:,0]=4.
    aux[1,:,1]=1.
    c=np.ones_like(lr)
    r=np.ones_like(c)
    now,gates=m.local(c,r,aux)
    assert m.revise("other",-1.,1.,0.)==0.
    for key,expected in (("identity",[True,False,False]),("other",[False,True,False]),
                         ("either",[True,True,False])):
        assert (m.revise(key,-1.,now[:,0,0],gates[key][:,0])>=0).tolist()==expected


def test_batched_rules_and_nominated_pair_agree(tmp_path):
    rng=np.random.default_rng(170)
    p=frontend.parent
    rows=rng.normal(size=(58,p.DEPTH,320)).astype("f")*.02
    for j,width in six.band.branch.w.VIEWS:
        rows[:,j,width:]=0.
    fields=frontend.paired(rng.normal(size=(58,2,256)),rng.normal(size=(58,2,256)))
    anchors=m.Bank()
    ref=frontend.Bank()
    old=0
    last=None
    for n in (6,11):
        sl=slice(5*old,5*n)
        ref.register(rows[sl],fields[sl],list("abcdefghijk"[old:n]),list(range(5*old,5*n)),
                     space=frontend.INPUT,params=None if old else dict(table=rng.normal(size=(4,139))*.01))
        info=anchors.register(ref.stages[-1][0].gate.gram,ref.names,ref.ids,space=ref.space)
        assert info["trials"]==[n*5*(n-1),n*5,n*5*(n-1)]
        f=tmp_path/f"anchor-{n}.npz"
        anchors.save(f)
        with np.load(f,allow_pickle=False) as state:
            assert not any(k.startswith("pi_") for k in state.files)
        anchors=runner.load(f,ref)
        _,controls,z,_=list(frontend.choices(ref,rows[-3:],fields[-3:]))[-1]
        table=runner.paired.step(anchors,len(anchors.sizes)-1,z,
            controls[:,:,[frontend.ARMS.index(k) for k in m.base.REFERENCE]],last,m)
        np.testing.assert_allclose(table[:,:,m.ARMS.index("floor_legacy")],
                                   table[:,:,m.ARMS.index("locked_clipped")])
        assert len(set(m.ARMS))==len(m.ARMS)==105
        np.testing.assert_allclose(table[:,:,m.ARMS.index("floor_plain")],
                                   table[:,:,m.ARMS.index("locked_clipped")])
        for key in m.TERMS:
            def col(prefix):
                return table[:,:,m.ARMS.index(prefix+"_"+key)]
            assert (col("floor")<=col("identity")).all() and (col("identity")<=col("either")).all()
            assert (col("either")<=col("live")).all()
        for j in (0,n-1):
            for arm in (m.PRIMARY,"birth_uniform","renew_pooled","identity_fixed_radius","unpenalized_plain","other_reverse"):
                v=runner.verify(anchors,ref,rows[-2],fields[-2],ref.names[j],space=frontend.INPUT,arm=arm)
                assert v["margin"]==pytest.approx(table[1,j,m.ARMS.index(arm)],abs=1.e-7)
        last,old=table,n
    with pytest.raises(ValueError):
        m.Bank.load(f,ref.names,ref.ids,[6,11],space="alternate")
    with pytest.raises(ValueError):
        runner.load(tmp_path/"anchor-6.npz",ref)
    with pytest.raises(ValueError):
        runner.verify(anchors,ref,rows[-1],fields[-1],"a",space=p.SPACE)
