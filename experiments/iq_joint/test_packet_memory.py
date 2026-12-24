import unittest
import numpy as np
import torch

import packet_memory_run as run
import packet_memory as q


class MemoryTest(unittest.TestCase):
    def test_nested_visibility(self):
        rx = np.repeat(np.arange(5),5000)
        mates = np.arange(len(rx))^1
        slots = (np.arange(len(rx))//2)%3
        a = run.bank.paired_rows(rx,mates,slots,500,40)
        self.assertEqual(np.unique(a).size,19200)
        self.assertGreaterEqual(a.min(),500)
        self.assertTrue((np.bincount(rx[a[:10].flatten()])==960).all())
        self.assertTrue((np.bincount(rx[a.flatten()])==3840).all())
        with self.assertRaises(ValueError):
            run.bank.paired_rows(rx,mates,(np.arange(len(rx))%2),500,40)
        with self.assertRaises(ValueError):
            run.signature("lora","PGT2")

    def test_attention_suppresses_padding_and_has_no_cross_packet_context(self):
        torch.manual_seed(11)
        for n,shape in ((256,(13,5)),(8192,(8,256))):
            read = torch.nn.Conv2d(64,24,1)
            memory = q.Memory(read,n)
            h = torch.randn(3,64,*shape)
            torch.testing.assert_close(memory(h),read(h))
            memory.out.weight.data.normal_(std=.01)
            ref = memory(h)
            changed = h.clone()
            changed[1:].normal_(std=80.)
            changed.flatten(2)[:,:,n//4:] = 123.
            z = memory(changed)
            torch.testing.assert_close(ref[0].flatten(1)[:,:n//4],z[0].flatten(1)[:,:n//4])
            torch.testing.assert_close(ref[:1],memory(h[:1]),rtol=.001,atol=.001)
            ref.square().mean().backward()
            for p in memory.parameters():
                self.assertTrue(p.grad.isfinite().all() and p.grad.abs().max()>0)

    def test_differentiable_recovery(self):
        torch.manual_seed(52)
        for side,n in run.b.N.items():
            model = run.dev.gain.q.EditBalance("PGT2",n).eval()
            x = torch.randn(2,n,dtype=torch.complex64)
            y = x+.1*torch.randn_like(x)
            with torch.no_grad():
                model.core.frame.phase.normal_(std=.02)
                model.core.frame.mix.normal_(std=.03)
                old = model(y)
            net = q.adapt(model,"PMR3")
            out = net(y)
            torch.testing.assert_close(out,old)
            def read(z):
                return z.real[:,:6],z.real[:,:18]
            loss,log = q.objective(out,old,y,x,x,torch.tensor([1,0]),read)
            self.assertEqual(len(log),len(q.FIELDS)-1)
            loss.backward()
            gradients = [(k,p.grad) for k,p in net.named_parameters() if p.grad is not None]
            self.assertTrue(all(k.startswith("core.read.") and g.isfinite().all() for k,g in gradients))
            self.assertGreater(float(net.core.read.out.weight.grad.abs().max()),0)
            print(side,run.size(net),sum(p.numel() for p in net.parameters() if p.requires_grad))
            with self.assertRaises(ValueError):
                net(y[:,:-1])


if __name__=="__main__":
    unittest.main()
