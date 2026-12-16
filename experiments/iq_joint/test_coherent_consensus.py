import unittest
import torch
from coherent_consensus import ARMS,Consensus,phase_tie,interpolate
from coherent_consensus_run import parents,run
from predict import modes
from panel import SCREEN_ARMS


class ConsensusTests(unittest.TestCase):
    def test_exact_known_phase_and_linear_drift(self):
        a=torch.ones(3,8192,dtype=torch.complex64)
        t=torch.arange(8192)
        b=a*1.5*torch.exp(1j*(.3+t*.004))
        aligned,quality=phase_tie(a,b,torch.zeros(3,1))
        torch.testing.assert_close(a,aligned,atol=2e-5,rtol=1e-4)
        torch.testing.assert_close(quality,torch.ones_like(quality),atol=2e-5,rtol=1e-4)
        fallback,_=phase_tie(a,b*0,torch.zeros(3,1))
        self.assertTrue(fallback.isfinite().all())

    def test_preserves_clean_and_mates_are_independent(self):
        torch.set_num_threads(2)
        a,b,c=torch.randn(3,4,256,dtype=torch.complex64).unbind(0)
        logits=torch.randn(4,3)
        for choice in ("scalar","ramp","three","coupled"):
            z=interpolate(a,b,c,logits,choice)
            torch.testing.assert_close(z[:1],interpolate(a[:1],b[:1],c[:1],logits[:1],choice))
            logits0=torch.tensor([[100.,-100.,-100.]]).expand(4,3)
            torch.testing.assert_close(interpolate(a,b,c,logits0,choice),a)

    def test_prediction_only_and_exact_parents(self):
        for idx,key in enumerate(ARMS):
            self.assertIn(key,SCREEN_ARMS)
            self.assertEqual(modes(key),["raw","restored"])
            names=[name for _,name in parents("wisig",key)]
            self.assertEqual(names,["O7","CP3"]+(["WC3"] if idx>=2 else []))
            with self.assertRaises(ValueError):
                run("train","wisig",key)
        with self.assertRaises(ValueError):
            parents("lora","WC3")
        with self.assertRaises(ValueError):
            run("score","lora","CC0")

    def test_torchscript_single_packet(self):
        torch.set_num_threads(2)
        with torch.no_grad():
            model=Consensus("CC3",256).eval()
            x=torch.randn(2,256,dtype=torch.complex64)
            model.posterior.basis.copy_(torch.randn_like(model.posterior.basis)/16)
            graph=torch.jit.freeze(torch.jit.trace(model,x[:1],check_trace=False))
            torch.testing.assert_close(graph(x[1:]),model(x[1:]),atol=2.e-5,rtol=1.e-4)
