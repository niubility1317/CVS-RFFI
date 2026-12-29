import numpy as np
import pytest
from experiments.osr import compact_revision as small,delayed_group_verifier as full
from experiments.osr.component_agreement_verifier import BIRTH


def test_compact_append_reload_and_all_birth_cohorts(tmp_path):
    rng=np.random.default_rng(431)
    names=tuple(f"tx_{i}" for i in range(26))
    ids=tuple(f"support_{i}" for i in range(130))
    saved={}
    episodes=[]
    current=small.Snapshot.initial(names[:6],ids[:30],space="reader")
    for n in BIRTH:
        h=full.normalizer(episodes)
        saved[n]=rng.normal(size=(13,n,6))
        file=tmp_path/f"revision-{n}.npz"
        current.save(file)
        with pytest.raises(FileExistsError):
            current.save(file)
        assert current.numeric_bytes==8*(BIRTH.index(n)+3)
        current=small.Snapshot.load(file,names[:n],ids[:n*5],space="reader")
        with pytest.raises(ValueError):
            small.Snapshot.load(file,names[:n],ids[:n*5],space="other")
        raw=tmp_path/f"normal-{n}.npz"
        np.savez(raw,version=full.VERSION,space=small.SPACE,names=names[:n],ids=ids[:5*n],bias=h,split=f"state{n}")
        recovered=small.Snapshot.from_full(raw,names[:n],ids[:5*n],space="reader",split=f"state{n}")
        np.testing.assert_allclose(recovered.totals,current.totals,atol=1.e-10)
        np.testing.assert_allclose(recovered.offsets,current.offsets,atol=1.e-10)
        for size,x in saved.items():
            for i,probe in enumerate(x):
                base=float(rng.normal())
                name=names[size-1]
                first=full.verify_one(base,probe,h,name=name,names=names[:size],registered_at=size)
                new=current.verify(base,name,probe[:,0],roster=names[:size],space="reader")
                assert new["margin"]==pytest.approx(first["margin"],abs=1.e-10)
                assert new["output"]==first["output"]
        with pytest.raises(ValueError):
            current.verify(0.,names[0],np.ones(6),roster=names[:6][::-1],space="reader")
        if n<26:
            after=BIRTH[BIRTH.index(n)+1]
            k=5*(after-n)
            data=rng.normal(size=(k,n,6))
            selected=rng.integers(0,n,size=k) if n!=11 else np.zeros(k,dtype=int)
            with pytest.raises(ValueError):
                current.append(names[n:after],ids[:k],data[:,:,0],selected,space="reader")
            episodes.append(full.arrival(data,selected))
            current=current.append(names[n:after],ids[n*5:after*5],data[:,:,0],selected,space="reader")


def test_single_weak_inactive_and_unknown_proposal():
    names=tuple("abcdef")
    initial=small.Snapshot.initial(names,range(30),space="x")
    assert initial.verify(0.,"a",np.ones(6),roster=names,space="x")["accepted"]
    with pytest.raises(ValueError):
        initial.verify(.1,"a",np.full(6,np.nan),roster=names,space="x")
    with pytest.raises(ValueError):
        initial.roster_for("not a member")
    with pytest.raises(ValueError):
        initial.append(tuple("ghijk"),range(30,55),np.ones((25,6)),np.full(25,6),space="x")
