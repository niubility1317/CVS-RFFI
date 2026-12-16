import unittest
import numpy as np
import torch
from wave_consistency import WaveConsistency, propagate, transpose, solve, ARMS
from wave_consistency_run import losses, run
from panel import SCREEN_ARMS
from predict import modes
from test_local_anchor import Readout


class ConsistencyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(61)

    def test_nonstationary_image_and_boundary_adjoint(self):
        x,y=torch.randn(2,3,256,dtype=torch.complex64).unbind(0)
        m=torch.rand_like(x.real)
        m[:,-24:]=0
        op=(1+.2*x,1+.2*y,.13*x,m)
        lhs=(propagate(x,op)*y.conj()).real.sum()
        rhs=(x*transpose(y,op).conj()).real.sum()
        torch.testing.assert_close(lhs,rhs,atol=2.e-5,rtol=2.e-5)
        w=torch.rand_like(m)*2
        def objective(z):
            return ((z-x).abs().square()+w*(propagate(z,op)-y).abs().square()).mean()
        self.assertLess(objective(solve(x,y,op,w)),objective(x))
        identical=(torch.ones_like(x),torch.ones_like(x),torch.zeros_like(x),torch.ones_like(m))
        torch.testing.assert_close(solve(x,y,identical,w*0+1),(x+y)/2,atol=2e-5,rtol=1e-5)

    def test_end_to_end_screen_and_teacher_freezing(self):
        ref=Readout().eval().requires_grad_(False)
        ids=np.repeat([0,2,3,4],2)
        x=torch.randn(6,256,dtype=torch.complex64)
        clean=x[ids]
        tag=torch.rand(8,4,16)
        tag[0,:,12]=0
        batch=ids,clean,clean+.2*torch.randn_like(clean),clean,torch.arange(8)%2,tag
        data=torch.view_as_real(x)
        cache=data,*ref(data)
        for key in ARMS:
            model=WaveConsistency(key,256)
            self.assertIn(key,SCREEN_ARMS)
            self.assertEqual(modes(key),["raw","restored"])
            value,_,_=losses(model,ref,torch.view_as_real,cache,"lora",batch,1.)
            value.backward()
            self.assertTrue(torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(),1.)))
            self.assertTrue(model.valid_gradient())
            self.assertTrue(all(p.grad is None for p in ref.parameters()))
        with self.assertRaises(ValueError):
            run("score","lora","WC3")
        with self.assertRaises(ValueError):
            WaveConsistency("CP3",256)

    def test_only_current_waveform(self):
        with torch.no_grad():
            for n in (256,8192):
                net=WaveConsistency("WC3",n).eval()
                v=torch.randn(3,n,dtype=torch.complex64)
                z=net(v)
                torch.testing.assert_close(z[:1],net(v[:1]),rtol=2e-4,atol=5e-5)
                self.assertTrue(z.isfinite().all())
                self.assertEqual(z.shape,v.shape)
                self.assertTrue((z-net(v,omit="solve")).abs().max()>0.)
