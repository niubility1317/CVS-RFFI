import unittest
import torch
from torch import nn
import relational_wave as q
import relational_wave_run as study


class RelationalTest(unittest.TestCase):
    def test_unique_scenes_and_physical_packet_coverage(self):
        batches = list(study.indices(torch.Generator().manual_seed(12)))
        self.assertEqual(len(batches),60)
        observations,controls = [],[]
        for rows,a,b,clean in batches:
            self.assertEqual(len(rows.unique()),24)
            self.assertTrue((a!=b).all())
            observations.extend([6*rows+a,6*rows+b])
            controls.append(clean)
        self.assertTrue(torch.equal(torch.cat(observations).sort().values,torch.arange(2880)))
        self.assertTrue(torch.equal(torch.cat(controls).sort().values,torch.arange(480)))
        with self.assertRaises(ValueError):
            study.signature("wisig","PMR3")

    def test_no_diagonal_or_clean_controls(self):
        z = torch.eye(24).repeat(2,1)
        a,b,spread = q.relations(torch.cat((z,torch.randn(8,24))),100*torch.eye(24),torch.eye(24))
        self.assertLess(float(a+b),1.e-8)
        self.assertGreater(float(spread),.9)
        mixed = torch.cat((z[:24],z[24:].roll(1,0)))
        a,b,_ = q.relations(mixed,100*torch.eye(24),torch.eye(24))
        self.assertTrue(a>0 and b>0)

    def test_scope_gradient_bound_and_packet_locality(self):
        class Anchor(nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = nn.Parameter(torch.tensor(.95))

            def forward(self,y):
                return y*self.scale

        def reader(x):
            return x.real[:,:8],x.real[:,:32]

        torch.manual_seed(156)
        x = torch.randn(24,256,dtype=torch.complex64)
        x = torch.cat((x,x,x[:8]))
        s = torch.randn_like(x)
        y = s+.08*torch.randn_like(x)
        s[-8:] = y[-8:] = x[-8:]
        kind = torch.tensor([2]*48+[0]*8)
        records = []
        for k in q.KEYS:
            torch.manual_seed(462)
            net = q.Recovery(k,256,Anchor())
            torch.testing.assert_close(net(y),net.backbone(y))
            loss,stats = q.objective(net,y,s,x,kind,reader)
            records.append(stats)
            self.assertTrue(torch.isfinite(stats).all())
            self.assertEqual(len(stats),len(q.FIELDS)-1)
            loss.backward()
            self.assertIsNone(net.backbone.scale.grad)
            self.assertGreater(float(net.output[-1].weight.grad.abs().max()),0)
            if k=="RLM3":
                self.assertGreater(float(net.packet[-1].weight.grad.abs().max()),0)
        a,b,c,d = [r[0] for r in records]
        torch.testing.assert_close(d-a,(b-a)+(c-a))
        self.assertTrue(b>a and c>a)
        for n in (256,8192):
            core = study.dev.gain.q.EditBalance("PGT2",n)
            model = q.Recovery("RLM3",n,core).eval()
            print(n,study.size(model),sum(p.numel() for p in model.parameters() if p.requires_grad))
            model.output[-1].weight.data.normal_(std=2.)
            with torch.no_grad():
                u = torch.randn(3,n,dtype=torch.complex64)
                old = core(u)
                out = model(u)
                self.assertTrue(torch.isfinite(out).all())
                self.assertTrue((q.rms(out-old)<=.10001*q.rms(old)).all())
                torch.testing.assert_close(out[:1],model(u[:1]),rtol=.001,atol=.001)
                with self.assertRaises(ValueError):
                    model(u[:,:-1])


if __name__=="__main__":
    unittest.main()
