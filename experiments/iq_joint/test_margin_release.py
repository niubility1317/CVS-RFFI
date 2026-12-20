import unittest
from unittest.mock import patch
import numpy as np
import torch
import margin_release as m
import margin_release_run as r


class MarginReleaseTests(unittest.TestCase):
    def test_same_side_sources_and_all_groups(self):
        self.assertEqual((len(m.ARMS),m.N),(160,20))
        for i,key in enumerate(m.ARMS):
            for side in ("lora","wisig"):
                info=r.metadata(side,key)
                self.assertEqual(info["source_field"],"CPK"+str(i//20*8))
                self.assertTrue(info["sources"][-1].endswith("r150/"+side+"/"+info["source_field"]+"/final.pt"))
                self.assertEqual(info["batch"],146 if i%20>=18 else 74)
                self.assertEqual(info["origin"],"MRL"+str(i//20*20))
                self.assertFalse(any(info[k] for k in ("target_reads","U_label_reads","f_updated")))
            self.assertIn(key,m.group(key))
        for side,key in [("wisig","MRL1"),("lora","CNR0"),("mixed","MRL0")]:
            with self.assertRaises(ValueError):
                r.run("train",side,key)

    def test_protect_only_when_joint_margin_hurt(self):
        before=torch.tensor([1.,1.,1.,-1.,-1.,.05])
        now=torch.tensor([1.1,.8,.2,.2,-.2,-.1])
        weights=torch.tensor([1.,1.,1.,1.,1.,0.])
        enter=lambda i:torch.stack(r.conditions(i,before,now,before>0,weights))
        self.assertEqual(enter(8).tolist(),[[0,1,1,0,0,0],[0,0,0,0,1,0]])
        self.assertEqual(enter(11).tolist(),[[0,0,1,0,0,0],[0,0,0,0,1,0]])
        self.assertEqual(enter(9)[1].sum(),0)
        self.assertEqual(enter(10)[0].sum(),0)
        delta=-torch.ones(6,4)
        def term(i):
            return r.branch_loss(i,before,now,before>0,weights,delta,torch.ones_like(delta))[0]
        for i in range(4):
            self.assertEqual(int(term(i).count_nonzero()),1)
            torch.testing.assert_close(term(i)+term(i+4),term(8))

    def test_independent_draws_and_peer_order(self):
        x=torch.randn(38,128,dtype=torch.complex64)
        s=torch.cat((x[:36],x))
        y=s+.01*torch.randn_like(s)
        m0=torch.nn.Module()
        m0.parent=torch.nn.Identity()
        def draw(signal):
            return r.extra_draws(m0,(y,y,signal,s,s),torch.Generator().manual_seed(99))
        v=draw(s)
        torch.testing.assert_close(v[0],draw(s)[0])
        self.assertFalse(torch.equal(v[0][:36],v[0][36:]))
        self.assertEqual(len(v[0]),72)
        with self.assertRaises(ValueError):
            draw(s.roll(1,0))
        labels=torch.arange(36).repeat(2)
        target=(torch.ones(72),labels,torch.ones(72))
        now=torch.zeros(72,requires_grad=True)
        cost,support=r.peer_loss(now,now.detach(),labels,torch.ones(72),target)
        cost.backward()
        self.assertEqual(float(support),1.)
        self.assertTrue((now.grad<0).all())
        with self.assertRaises(ValueError):
            r.peer_loss(now,now.detach(),labels.roll(1),torch.ones(72),target)

    def test_projection_releases_only_the_specified_mode(self):
        torch.manual_seed(31)
        a=torch.randn(3,512,dtype=torch.complex64)
        u=a/m.rms(a)
        modes=[u,u.conj(),u*(u.abs().square()-1),u*torch.linspace(-1,1,512)]
        for i,v in enumerate(modes):
            for skip in range(4):
                size=float(m.partial_project(a,v,skip).norm()/v.norm())
                if i==skip:
                    self.assertGreater(size,.5)
                else:
                    self.assertLess(size,.001)

    def test_fixed_and_multiscale_observation_locality(self):
        torch.manual_seed(73)
        template=m.prior.previous.Actions()
        template.add_direction()
        wide=m.MultiScale()
        a=torch.randn(4,256,dtype=torch.complex64)
        d=.01*torch.randn(4,2,256,dtype=torch.complex64)
        features=(torch.randn(4,352),torch.randn(4,16,60),torch.randn(4,16,256),
                  torch.randn(4,6,256,dtype=torch.complex64))
        for i in range(20):
            head=m.Direction(template,wide,i)
            with torch.no_grad():
                if i>=16:
                    self.assertIsNone(head.gains)
                    head.extra.merge[-1].weight.normal_(0,.04)
                else:
                    head.extra[-1].weight.normal_(0,.04)
            y,w,_=head(a,d,features)
            alone=head(a[:1],d[:1],tuple(t[:1] for t in features))[0]
            torch.testing.assert_close(y[:1],alone,atol=.00001,rtol=.0001)
            y.abs().mean().backward()
            self.assertTrue(any(p.grad is not None and p.grad.norm()>0 for p in head.extra.parameters()))

    def test_packed_pairs_match_native_scorer(self):
        import score_motion_field as score
        rng=np.random.default_rng(151)
        arms=("a","b","c")
        refs=("p","q")
        rx=np.array([1,1,2,2,2,3,4,4,4,4,4])
        hits={k:rng.random((7,len(rx)))>.35 for k in arms+refs}
        hits["b"]=hits["p"].copy()
        with patch.multiple(score,ARMS=arms,REFS=refs,REPLICAS=False,SAMPLE_REPEAT=False):
            first=list(score.compare(hits,rx))
        second=list(score.compare_packed(hits,rx,arms,refs))
        self.assertEqual([t[:2] for t in first],[t[:2] for t in second])
        np.testing.assert_allclose([t[2:] for t in first],[t[2:] for t in second],atol=1.e-12,rtol=0)
        with self.assertRaises(ValueError):
            list(score.compare_packed(dict(hits,b=hits["b"][:6]),rx,arms,refs))
