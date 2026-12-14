import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import torch
from torch import nn
import bindings as b
import dispatch
from measurement import ARMS, NativeMeasurement, physical_loss
from measure_run import validate_source
from iq_inverse import power


class MeasurementTests(unittest.TestCase):
    def test_denial_and_queue(self):
        wrong=dict(side="wisig",stage="S3",source=str(b.PARENT/"wisig"),steps=6000,
                   seed=2026121511,target_reads=0,U_label_reads=0,initialization="scratch")
        with self.assertRaises(ValueError):
            validate_source("lora","S3",wrong)
        import subprocess
        called=[]
        class Fake:
            pid=1
            def poll(self):
                return 0
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def proc(cmd,**kw):
                log=Path(kw["stdout"].name)
                job=cmd[3:]
                called.append(job)
                if job[0]=="smoke":
                    kw["stdout"].write(b"REAL_CHECKPOINT_NO_QUERY_PASS")
                else:
                    dest=log.parents[1]/job[1]/job[2]
                    (dest/{"train":"frozen.json","predict":"complete.json","score":"metrics.json"}[job[0]]).touch()
                return Fake()
            with patch.object(dispatch,"ROOT",root/"previous"),patch.object(dispatch,"available",return_value=list(range(8))), \
                  patch.object(subprocess,"Popen",proc), patch.object(dispatch.time,"sleep",return_value=None):
                dispatch.schedule(True)
            for side in b.SIDES:
                for a in ARMS:
                    self.assertEqual([x[0] for x in called if x[1:]==[side,a]],
                                     ["train","predict"]+(["score"] if side=="wisig" else []))

    def test_native_gain_and_gradient(self):
        device="cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(2)
        for n in (256,8192):
            x=torch.randn(4,n,dtype=torch.complex64,device=device)
            y=x+.1*torch.randn_like(x)
            for arm in ARMS:
                znet=NativeMeasurement(arm).to(device)
                z,rx,logits=znet(y,aux=True)
                torch.testing.assert_close(rx,y)
                val=physical_loss(z,rx,logits,y,x,x,torch.tensor([0,1,1,0],device=device))
                val.backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in znet.parameters()))
                with torch.no_grad():
                    znet.gain.net[-1].bias.fill_(.3)
                    expected=y*(1+.98*torch.tanh(torch.tensor(.3,device=device)))
                    torch.testing.assert_close(znet(y,omit="time"),expected,atol=2e-5,rtol=1e-4)
                    torch.testing.assert_close(znet(y)[:1],znet(y[:1]),atol=2e-5,rtol=1e-4)


if __name__=="__main__":
    unittest.main()
