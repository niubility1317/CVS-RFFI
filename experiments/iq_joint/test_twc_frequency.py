import unittest
from unittest.mock import patch

import torch
from torch import nn

import twc_frequency as q
import twc_frequency_run as run
from sfx5_mobile import size


class TestFrequency(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(923)

    def test_frequency_ramp_and_resynthesis(self):
        t = torch.arange(8192)-4095.5
        slope = torch.tensor([0.,-1.5,2.])[:,None]
        pilot = torch.exp(1j*torch.randn(1,8192))
        signal = pilot*torch.exp((2j*torch.pi/8192)*slope*t)
        phase = q.ramp(signal,pilot)
        corrected = signal*phase.conj()
        self.assertLess((corrected-pilot).abs().mean(),.04)
        torch.testing.assert_close(signal,corrected*phase)
        torch.testing.assert_close(q.ramp(signal[1:2],pilot),phase[1:2])
        torch.testing.assert_close(q.ramp(0*signal,pilot),torch.ones_like(phase))
        for width in (64,256):
            delta = .1*torch.randn_like(signal)
            y = q.innovation(signal,delta,0*delta,width)
            torch.testing.assert_close(y,delta,rtol=.0001,atol=.00005)

    @torch.no_grad()
    def test_initial_spectral_controls(self):
        for n in (256,8192):
            raw = torch.randn(3,n,dtype=torch.complex64)
            k1,k2 = "FRQ3","FRQ9"
            torch.manual_seed(81)
            first=q.FrequencyStudent(k1,n).eval()
            torch.manual_seed(81)
            second=q.FrequencyStudent(k2,n).eval()
            first.frame.fit(torch.randn(64,n,dtype=raw.dtype)/n**.5,torch.ones(64))
            second.frame.load_state_dict(first.frame.state_dict())
            first.read.weight.normal_(std=.002)
            second.read.load_state_dict(first.read.state_dict())
            torch.testing.assert_close(first(raw),second(raw),rtol=.0001,atol=.0001)
            torch.testing.assert_close(second(raw[:1]),second(raw)[:1],rtol=.001,atol=.001)
            second.read.weight.zero_()
            second.read.bias.zero_()
            z,obs,*_ = second.details(raw,*second.observe(raw))
            torch.testing.assert_close(z,obs)

    def test_evidence_and_gradients(self):
        def fake(reader,out,side):
            return out.real[:,:8],out.imag[:,:16]
        x = torch.randn(52,256,dtype=torch.complex64)
        for k in ("FRQ0","FRQ4","FRQ6","FRQ11"):
            net = q.FrequencyStudent(k,256).eval()
            net.frame.fit(torch.randn(64,256,dtype=x.dtype)/16,torch.ones(64))
            a,b = q.groups(net)
            z,logit = net.observe(x)
            batch = dict(y=x,initial=z,logit=logit,final=.81*x,observation=x,z=x,
                edits=torch.randn(52,2,256,dtype=x.dtype)*.01,features=torch.randn(52,16,128),
                clean_scores=torch.randn(52,8),teacher_scores=torch.randn(52,8),
                teacher_feature=torch.randn(52,16),paired_iq=x)
            with patch.object(q.prior.modes.mp.previous.b,"forward",side_effect=fake):
                value,log = q.accumulate(net,k,nn.Linear(64,128),batch,None,lambda z:z,"wisig",1.)
            self.assertTrue(value.isfinite())
            self.assertEqual(len(log)+1,len(q.NAMES))
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in a+b))
            lo = q.FrequencyStudent(k,8192)
            self.assertEqual([(s,t.shape) for s,t in net.named_parameters()],
                             [(s,t.shape) for s,t in lo.named_parameters()])
            for side,m in (("wisig",net),("lora",lo)):
                meta = dict(**run.signature(side,k),**size(m))
                run.validate(side,k,meta)
                for bad in (dict(parent_key="FMR6"),dict(target_reads=1),dict(f_updated=True),
                            dict(U_label_reads=1),dict(real_scalars=1000000)):
                    with self.assertRaises(ValueError):
                        run.validate(side,k,dict(meta,**bad))
