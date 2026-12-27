import unittest
import torch
import peer_cycle as q


class Fake(torch.nn.Module):
    cut = "cut"
    def prefix(self,y):
        return dict(base=y,tc=y*.99,cut=y*1.02)

    def finish(self,y,taps):
        return self(y),None,None

    def forward(self,y):
        return y/(1.+y.abs()*.05)


class PeerTests(unittest.TestCase):
    def test_mean_masks_and_tail(self):
        torch.set_num_threads(2)
        x = torch.randn(3,96,64)
        y = q.PeerBlock(1,False).aggregate(x,5)
        for i in range(64):
            other = [j for j in range(i%5,64,5) if j!=i]
            torch.testing.assert_close(y[:,:,i],x[:,:,other].mean(-1))
        atk = q.PeerBlock(1,True)
        # Each period appears only as a query of its own row, never as a value.
        x.zero_()
        x[:,:,2] = 1.
        self.assertTrue((atk.aggregate(x,5)[:,:,2]==0).all())
        self.assertTrue(torch.isfinite(atk.aggregate(x,5)).all())

    def test_tied_training_and_inference(self):
        torch.manual_seed(2026122401)
        torch.set_num_threads(2)
        for n in (256,8192):
            y = torch.randn(2,n,dtype=torch.complex64)
            models = {k:q.Recovery(k,Fake(),n) for k in q.KEYS}
            for i in (0,1):
                mix,plain = q.group_keys(i)
                net = models[plain]
                torch.testing.assert_close(net(y),net.backbone(y))
                torch.nn.init.normal_(net.field.head[-1].weight,0.,.01)
                net(y).abs().mean().backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))
                models[mix].load_state_dict(net.state_dict(),strict=True)
                together = q.grouped({k:models[k] for k in (mix,plain)},y)
                for k,z in together.items():
                    torch.testing.assert_close(z,torch.cat([models[k](t[None]) for t in y]),atol=.001,rtol=.001)
            with self.assertRaises(ValueError):
                q.grouped(models,y)
            with self.assertRaises(ValueError):
                net(y[:,:-1])
