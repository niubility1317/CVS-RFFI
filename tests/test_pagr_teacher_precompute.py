"""Contract checks for the two training-pair banks. No model or real data."""
import json
import numpy as np
import pytest

from experiments import pagr_teacher_precompute as prep


def test_storage_reordering_and_tx_visibility(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    monkeypatch.setitem(prep.SOURCES, "wisig", ("source", 10, 10, 2, 256))
    roles = {"L_s": list(range(10)), "U_s": list(range(10, 20)), "V": [20]}
    contract = dict(role_ids=roles, counts={k:len(v) for k,v in roles.items()})
    (root / "source_contract.json").write_text(json.dumps(contract), encoding="utf8")
    for role in ("L_s", "U_s"):
        ids = np.array(roles[role])
        m = dict(ids=ids, rx_i=ids % 5, day_i=ids % 3, domain=ids % 5)
        if role == "L_s":
            m["y"] = ids % 2
        np.savez(root / (role+"_metadata.npz"), **m)
        stored = np.roll(ids, 3)
        np.savez(root / (role+"_index.npz"), ids=stored)
        x = np.zeros((10,2,256), np.float32)
        x[:,0] = stored[:,None]+1
        np.save(root / (role+"_x.npy"), x)

    def read_bank(subdir):
        d = tmp_path / subdir
        d.mkdir()
        return prep.sources(tmp_path, "wisig", d)

    meta, moved = read_bank("valid")
    clean = np.load(tmp_path / "valid/clean.npy")
    assert moved == {"L_s":10, "U_s":10}
    np.testing.assert_array_equal(clean[:,0].real, np.arange(1,21))
    np.testing.assert_array_equal(meta["tx"][:10], np.arange(10) % 2)
    assert (meta["tx"][10:] == -1).all()
    np.savez(root / "U_s_metadata.npz", **m, y=np.zeros(10))
    with pytest.raises(ValueError, match="TX visibility"):
        read_bank("forbidden")


@pytest.mark.parametrize("side", ["wisig","lora"])
def test_coverage_and_pair_interventions(side):
    _, nl, nu, nt, _ = prep.SOURCES[side]
    rx = np.tile(np.repeat(np.arange(5), nl//nt//5), nt)
    tx = np.repeat(np.arange(nt), nl//nt)
    order = np.random.default_rng(105).permutation(nl)
    meta = dict(tx=tx[order], rx_i=rx[order])
    visits = prep.make_plan(side, meta, 45, 0)
    private = np.empty((nl+nu,6), dtype=np.int8)
    for k, v in enumerate(visits):
        idx = v["ids"]
        assert np.all((idx<nl).sum((1,2)) == 4)
        labeled = idx[idx<nl].reshape(-1,4)
        t, r = meta["tx"][labeled], meta["rx_i"][labeled]
        for z in (t,r):
            assert np.all((np.diff(np.sort(z, axis=1), axis=1)>0).sum(1)==1)
        assert np.all(np.diff(np.sort(5*t+r,axis=1),axis=1)>0)
        private[idx,k] = v["scene"][...,1]
        assert (v["channel"][...,0] == v["channel"][:,:,:1,0]).all()
        for key, mask in (("channel",v["extra"]!=2),("session",v["extra"]==0)):
            fields = v[key]
            parent = np.take_along_axis(fields,np.maximum(v["parent"],0)[...,None],axis=-1)[...,0]
            np.testing.assert_array_equal(fields[...,2]==parent, mask)
        assert np.all(np.sort(v["permutation"],axis=1)==np.arange(120))
    assert (np.sort(private,axis=1)==np.arange(6)).all()
    next_cycle = prep.make_plan(side, meta, 45, 1)
    assert not np.intersect1d(visits[0]["noise"], next_cycle[0]["noise"]).size
