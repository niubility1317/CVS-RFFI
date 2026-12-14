import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import sys
import types
import bindings
import numpy as np
import torch
from bindings import roles, VIEWS, save
from iq_inverse import action, adjoint, divergence, gradient, JointIQ, paired_loss
from predict import check_frozen
from score import validate, summarize


class JointTests(unittest.TestCase):
    def test_other_domain_parent_and_frozen_arm_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bindings,"PARENT",Path(tmp)):
            base=Path(tmp)/"lora"/"base"
            base.mkdir(parents=True)
            meta=dict(side="wisig",stage="base",seed=2026122611,steps=12000,target_reads=0,
                      U_label_reads=0,teacher=False,parent=None)
            save(base/"frozen.json",meta)
            with self.assertRaises(ValueError):
                bindings.source_parent("lora")
            with self.assertRaises(ValueError):
                check_frozen(dict(meta,stage="R6",steps=6000,parent="base"),"lora","R6")

    def test_wisig_reader_archive_without_dura_module(self):
        # The historical reader changes the package path to a release without dura_baseline.
        archive=types.ModuleType("experiments.pamf_repl_view_shuffle")
        archive.__path__=[]
        run="20261027-phase1-pamf-repl-shuffled-views-m16-r02"
        row="main_split-repl-shuffled_time-3view-s2026092701"
        with tempfile.TemporaryDirectory() as tmp, patch.object(bindings,"SIM",Path(tmp)), \
                patch.dict(sys.modules,{"experiments":types.ModuleType("experiments"),
                                        "experiments.pamf_repl_view_shuffle":archive}):
            root=Path(tmp)/run
            (root/"configs").mkdir(parents=True)
            save(Path(tmp)/"runtime.json",{"recognizer_run":str(root)})
            for kind in ["predict","score"]:
                save(root/"configs"/f"{kind}__{row}.json",dict(
                    run_id=run,row_id=row,model_seed=2026092701 if kind=="predict" else 2026092702))
            self.assertEqual(bindings.wisig_config("predict")["row_id"],row)
            with self.assertRaises(ValueError):
                bindings.wisig_config("score")

    def test_legacy_model_name_is_free(self):
        import sys
        import fit
        self.assertNotIn("model", sys.modules)
        self.assertFalse(Path(fit.__file__).with_name("model.py").exists())

    def test_real_adjoint(self):
        z, q, mirror=torch.randn(3,2,256,dtype=torch.complex128)
        h=torch.randn(2,6,256,dtype=z.dtype)
        dot=lambda x,y:(x.conj()*y).real.sum()
        torch.testing.assert_close(dot(action(z,h,mirror),q),dot(z,adjoint(q,h,mirror)))
        torch.testing.assert_close(dot(gradient(z),q),dot(z,divergence(q)))

    def test_lengths_and_gradients(self):
        torch.set_num_threads(2)
        for n in [256,8192]:
            net=JointIQ()
            x=torch.randn(2,n,dtype=torch.complex64)
            z,aux=net(x,aux=True)
            paired_loss(z,aux,x,x,torch.tensor([0,1])).backward()
            self.assertEqual(x.shape,z.shape)
            for head in (net.channel,net.noise,net.detail):
                self.assertTrue(head[-1].weight.grad.abs().max()>0)
            with torch.no_grad():
                torch.testing.assert_close(z[:1],net(x[:1]),atol=2e-5,rtol=1e-4)
                self.assertTrue(net(x,"N").isfinite().all())
                self.assertTrue(net(x,"H").isfinite().all())

    def test_role_and_freeze(self):
        for role in ("U_s","V","target"):
            with self.assertRaises(ValueError):
                roles("lora",role,labels=True)
        with self.assertRaises(ValueError):
            check_frozen(dict(side="lora",stage="R6",seed=2026122611,steps=6000,
                         target_reads=1,U_label_reads=0,parent="base"),"lora","R6")

    def test_seven_views_before_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)
            save(f/"complete.json",dict(side="lora",arm="R3",views=VIEWS,
                 modes=["raw","restored"],truth_read=False))
            data={"r__"+v:np.zeros((2,3)) for v in VIEWS[:-1]}
            np.savez(f/"predictions.npz",**data)
            with self.assertRaises(KeyError):
                validate(f,"lora","R3",{"r":2})
            data["r__"+VIEWS[-1]]=np.full((2,3),10)
            np.savez(f/"predictions.npz",**data)
            with self.assertRaises(ValueError):
                validate(f,"lora","R3",{"r":2})
        row=summarize(np.array([[[0,1,0],[1,0,0],[0,1,0]]]),np.array([0,0,1]),["raw","restored"],2)
        self.assertEqual((row["restored"]["fix"],row["restored"]["harm"]),(2,1))


if __name__=="__main__":
    unittest.main()
