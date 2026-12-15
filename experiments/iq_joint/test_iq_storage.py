from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import bindings as b


class BindingTests(unittest.TestCase):
    def test_distinct_iq_and_contract_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            ids=np.array(list("abcdef"))
            order=[3,1,2,5,4,0]
            b.save(root/"source_contract.json",dict(counts={"L_s":6,"U_s":6},
                   role_ids={"L_s":ids.tolist(),"U_s":ids.tolist()}))
            for role in ("L_s","U_s"):
                np.save(root/(role+"_x.npy"),np.ones((6,2,256),np.float32))
                np.savez(root/(role+"_metadata.npz"),ids=ids,rx_i=np.array([1,2,3,4,5,1]),
                         **({"y":np.arange(6)} if role=="L_s" else {}))
                np.savez(root/(role+"_index.npz"),ids=ids[order])
            with patch.object(b,"F0",root),patch.dict(b.ROLES,wisig=(6,6)):
                _,rx,y=b.roles("wisig","L_s",labels=True)
                np.testing.assert_array_equal(rx,[4,2,3,1,5,1])
                np.testing.assert_array_equal(y,order)
                _,urx,uy=b.roles("wisig","U_s")
                self.assertIsNone(uy)
                np.testing.assert_array_equal(urx,rx)
                with self.assertRaises(ValueError):
                    b.roles("wisig","U_s",labels=True)
                np.savez(root/"L_s_index.npz",ids=ids[[0,0,2,3,4,5]])
                with self.assertRaises(ValueError):
                    b.roles("wisig","L_s",labels=True)

    def test_legacy_holdout_set_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(b,"F0",Path(tmp)):
            rx=np.repeat(np.arange(5),80)
            np.savez(Path(tmp)/"U_s_metadata.npz",rx_i=rx)
            rng=np.random.default_rng(b.SEED)
            ref=np.concatenate([rng.choice(np.flatnonzero(rx==r),60,replace=False) for r in range(5)])
            np.testing.assert_array_equal(b.held_ids("wisig"),ref)
