import tempfile
from pathlib import Path
import unittest
import torch
import numpy as np
import odd_probe as q
import probe_views as launch
import bindings as b
from score import validate


class TestOdd(unittest.TestCase):
    def test_native_contract(self):
        torch.set_num_threads(2)
        torch.manual_seed(10)
        class Nonlinear(torch.nn.Module):
            def forward(self,x):
                return x+.2*x.abs().square()*x
        for n in (256,8192):
            y = torch.randn(4,n,dtype=torch.complex64)
            models = {k:q.Recovery(k,Nonlinear(),n) for k in q.KEYS}
            joint = q.grouped(models,y)
            for k,m in models.items():
                torch.testing.assert_close(joint[k],torch.cat([m(t[None]) for t in y]),atol=.001,rtol=.001)
                z = m.backbone(y)
                self.assertTrue((q.rms(joint[k]-z)/q.rms(z)<.04001).all())
                with self.assertRaises(ValueError):
                    m(y.real)
                with self.assertRaises(ValueError):
                    m(y[:,:-1])
            t = torch.linspace(-1.,1.,n)
            d = q.tangent(y,(2+1j)*y+1j*t*y,True)
            self.assertLess(d.abs().max(),1.e-5)
            zero = torch.zeros(4,2,n,dtype=torch.complex64)
            torch.testing.assert_close(q.contract(y,zero),y)
            self.assertLess(q.contract(y,torch.stack((y,y),1)).norm(),y.norm())
        with self.assertRaises(ValueError):
            q.Recovery("NSE3",Nonlinear(),256)

    def test_complete_and_order(self):
        jobs = {v[0]:v for v in launch.tasks(Path("root"),q.KEYS)}
        self.assertEqual(len(jobs),28)
        for side in b.SIDES:
            name = side+"-score-join"
            self.assertEqual(set(jobs[name][3]),{side+f"-predict-part{i}" for i in range(7)})
            for k in q.KEYS:
                self.assertEqual(jobs[side+"-score-"+k][3],[name])
        for bad in (False,True):
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                for i,v in enumerate(b.VIEWS):
                    info = {}
                    for k,n in b.SPLITS.items():
                        order = np.arange(n//5)
                        info[k+"__ids"] = order[::-1] if i==6 and bad else order
                        info[k+"__"+v] = np.zeros((len(order),3),dtype=np.float32)
                    np.savez_compressed(folder/f"part{i}.npz",**info,seconds=.5)
                if bad:
                    with self.assertRaises(ValueError):
                        launch.merge_one(folder,"wisig","OPR3")
                    self.assertFalse((folder/"complete.json").exists())
                else:
                    launch.merge_one(folder,"wisig","OPR3")
                    data,_ = validate(folder,"wisig","OPR3",b.SPLITS)
                    self.assertEqual(data.shape,(7,33600,3))  # raw, restored, relative IQ change


if __name__=="__main__":
    unittest.main()
