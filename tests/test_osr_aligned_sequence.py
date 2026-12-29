import json
from pathlib import Path
import numpy as np
import pytest
from experiments.osr import aligned_sequence as seq
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sequence_fixed_inputs():
    c=json.loads(Path("configs/osr_aligned_129.json").read_text())
    check_config(c)
    assert scheme(c) is seq
    for field in ("classifier_ref","paired_ref","evidence_ref","capsule","splits","aligned_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{field:"other"}))


def test_expansion_and_isolation():
    rng=np.random.default_rng(43)
    last=one=None
    for n in (6,11,16,26):
        x,y,g=rng.normal(size=(3,10,n))
        o=rng.normal(size=10)
        new=seq.extend(last,x,y,g,o)
        one=seq.extend(one,x[:1],y[:1],g[:1],o[:1])
        np.testing.assert_allclose(new[:1],one)
        k=0 if last is None else last.shape[1]
        if k:
            for key in ("locked_plane","locked_paired",seq.PRIMARY):
                j=seq.ARMS.index(key)
                assert (new[:,:k,j] <= last[:,:,j]).all()
            np.testing.assert_equal(new[:,:k,3],last[:,:,3])
        np.testing.assert_equal(new[:,k:,seq.ARMS.index(seq.PRIMARY)],(x+g)[:,k:])
        last=new


def test_fit_and_claim_permutation():
    rng=np.random.default_rng(129)
    x=rng.normal(size=(6,6,5,10))
    x+=rng.normal(size=(6,6,1,10))
    def fit(x):
        v=x.reshape(6,30,10)
        return seq.calibrate(v@v.transpose(0,2,1))
    w=fit(x)
    perm=[3,0,2,4,1,5]
    np.testing.assert_allclose(w,fit(x[:,perm,::-1]),rtol=1e-8,atol=1e-8)
    z=rng.uniform(-1.,1.,(13,6,6))
    np.testing.assert_allclose(seq.correction(z,w)[:,perm],seq.correction(z[:,:,perm],w))
    np.testing.assert_allclose(seq.correction(z[:1],w),seq.correction(z,w)[:1])
    with pytest.raises(ValueError):
        seq.calibrate(np.zeros((6,28,28)))


def test_two_prefix_live_matches_archive(tmp_path):
    from experiments.osr.sequence_snapshot import load_snapshot
    p=seq.parent
    rng=np.random.default_rng(108)
    x=rng.normal(size=(11,5,p.DEPTH,320)).astype('f')*.02
    from experiments.osr import six_response as six
    for j,width in six.band.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    original=seq.Sequence()
    table=bank=None
    previous=0
    for n in [6,11]:
        bank=p.Membership.register(list("abcdefghijk"[previous:n]),list(range(5*previous,5*n)),
                 x[previous:n],previous=bank,params=dict(table=rng.normal(size=(4,139))*.01)
                 if not previous else None,space=p.SPACE)
        bank.save(tmp_path/f"state-{n}.npz")
        original.register(bank)
        previous=n
        s,_,_,z=bank.gate.full(x[-1,0][None])
        plane=bank.table(s,z)[:,:,2]
        g=seq.correction(z[:,:6],original.stages[-1][1])
        table=seq.extend(table,plane,plane,g,s[:,4])
    f=tmp_path/"verification.npz"
    original.save(f)
    state=seq.Sequence.load(f,tmp_path)
    compact=load_snapshot(f,tmp_path/"state-11.npz")
    with pytest.raises(ValueError):
        load_snapshot(f,tmp_path/"state-6.npz")
    assert np.shares_memory(compact.stages[0][0].gate.x,compact.stages[1][0].gate.x)
    for i in [0,10]:
        obs=state.verify_claim(x[-1,0],bank.names[i],space=p.SPACE)
        assert obs==compact.verify_claim(x[-1,0],bank.names[i],space=p.SPACE)
        assert obs["margin"]==pytest.approx(table[0,i,seq.ARMS.index(seq.PRIMARY)])
    with pytest.raises(ValueError):
        state.verify_claim(x[0,0],"a",space="legacy")
    with pytest.raises(ValueError):
        state.verify_claim(x[0,0],"absent",space=p.SPACE)
    with pytest.raises(ValueError):
        state._append(bank,original.stages[-1][1])
