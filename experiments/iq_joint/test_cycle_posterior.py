import unittest
import tempfile
from pathlib import Path, PureWindowsPath
import torch
import numpy as np

import cycle_posterior_run as task
from cycle_posterior import CyclePosterior, invert, targets, subspace, RANK
from test_local_anchor import Readout
from predict import modes
from export_unified_g import native_model
from panel import SCREEN_ARMS


class PosteriorTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(60)

    def test_physical_inverse_and_gauge(self):
        trace=torch.zeros(4,4,16)
        trace[...,0]=1
        trace[...,1]=.33
        trace[...,7]=4.
        trace[...,11]=1.
        estimate=targets(trace)
        x=torch.randn(4,256,dtype=torch.complex64)
        y=x+.33*torch.roll(x,4,1)
        out=invert(y,estimate)
        self.assertLess((x-out).abs().mean(),.02)
        self.assertGreater((x-y).abs().mean(),.2)
        torch.testing.assert_close(task.phase_match(x,1j*x),1j*x,atol=1e-5,rtol=1e-5)
        trace[...,0:3],trace[...,3:6]=torch.zeros_like(trace[...,:3]),trace[...,0:3].clone()
        torch.testing.assert_close(estimate,targets(trace))

    def test_real_basis_and_contract(self):
        rng=np.random.default_rng(92)
        bank=rng.normal(size=(140,2,256)).astype(np.complex64)
        basis,eigen=subspace(bank,92,count=128)
        torch.testing.assert_close(basis@basis.mH,torch.eye(RANK,dtype=basis.dtype),atol=2e-5,rtol=2e-5)
        self.assertTrue(torch.all(eigen[1:]<=eigen[:-1]))
        with self.assertRaises(ValueError):
            CyclePosterior("UG16",256)
        with self.assertRaises(ValueError):
            task.run("score","lora","CP3")
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            folder=root/"lora"/"CP3"
            folder.mkdir(parents=True)
            task.b.save(folder/"frozen.json",task.contract("wisig","CP3",task.b.RUNS/task.b.RX_RUN/"wisig"))
            with self.assertRaisesRegex(ValueError,"Wrong cycle"):
                native_model("lora","CP3",root)

    def test_source_path_survives_windows_export(self):
        remote="/home/example/runs/source/lora"
        meta=task.contract("lora","CP3",PureWindowsPath(remote))
        self.assertEqual(meta["source"],remote)

    def test_single_input_no_cross_packet_attention(self):
        for n in (256,8192):
            model=CyclePosterior("CP3",n).eval()
            with torch.no_grad():
                model.basis.copy_(torch.randn_like(model.basis)/n**.5)
                y=torch.randn(2,n,dtype=torch.complex64)
                result=model(y)
                torch.testing.assert_close(result[:1],model(y[:1]),rtol=2e-4,atol=5e-5)
                self.assertEqual(y.shape,result.shape)
                self.assertTrue(result.isfinite().all())
                with self.assertRaises(ValueError):
                    model(y[:,:128])

    def test_objective_and_frozen_reader(self):
        ref=Readout().eval().requires_grad_(False)
        ids=np.repeat([0,2,3,4],2)
        bank=torch.randn(5,256,dtype=torch.complex64)
        x=bank[ids]
        signal=x*.9
        data=torch.view_as_real(bank)
        cache=data,*ref(data)
        trace=torch.rand(8,4,16)
        trace[0,:,12]=0
        batch=ids,x,signal+.12*torch.randn_like(x),signal,torch.arange(8)%2,trace
        for key in task.ARMS:
            self.assertIn(key,SCREEN_ARMS)
            self.assertEqual(modes(key),["raw","restored"])
            net=CyclePosterior(key,256)
            net.basis.copy_(torch.randn_like(net.basis)/16.)
            loss,keep,stats=task.losses(net,ref,torch.view_as_real,cache,"lora",batch,1.)
            loss.backward()
            self.assertTrue(all(p.grad is None for p in ref.parameters()))
            self.assertGreater(net.channel[-1].weight.grad.norm(),0)
            self.assertGreater(net.decode[-1].weight.grad.norm(),0)
            self.assertTrue(torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(),1.)))
            self.assertEqual(stats.numel(),3)
            self.assertEqual(keep.numel(),8)
            self.assertFalse(hasattr(net,"base"))
            self.assertFalse(hasattr(net,"reader"))
