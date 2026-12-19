import unittest
import torch
import contrast_geometry as m
import contrast_geometry_run as r


class GeometryTests(unittest.TestCase):
    def test_contract_and_packet_locality(self):
        with self.assertRaises(ValueError):
            m.Frames(1024)
        with self.assertRaises(ValueError):
            m.Frames(256)(torch.randn(1,8192,dtype=torch.complex64))
        model=m.PairGeometry().eval()
        for n,s in [(256,1),(8192,6)]:
            preprocess=m.Frames(n)
            if n==8192:
                preprocess.scale.fill_(1)
            y=torch.randn(3,4,n,dtype=torch.complex64)
            frames=preprocess(y.flatten(0,1)).view(3,4,s,2,256)
            all_rows=model(frames)
            single=model(preprocess(y[0])[None])
            for key,t in all_rows.items():
                torch.testing.assert_close(t[:1],single[key],atol=2e-5,rtol=1e-4)
            self.assertEqual(all_rows["features"].shape,(3,4,s,4,160))
            self.assertEqual(all_rows["reference"].shape,(3,s,4,160))

    def test_pair_direction_and_conflict_prior(self):
        x=torch.tensor([[1.,0.,0.,1.]])
        self.assertEqual(m.compare(x).tolist(),[[-1.,-1.,0.,0.,1.,1.]])
        target=torch.tensor([[3.,0.,0.]])
        logits=torch.tensor([[[3.,0.,0.],[0.,3.,0.],[0.,3.,0.],[3.,0.,0.]]])
        states,benefit=r.outcomes(logits,target,torch.ones(1))
        self.assertEqual(states.tolist(),[[2,2,3,0,1,1]])
        torch.testing.assert_close(benefit.sign(),m.compare(x))
        memory=r.ConflictReplay()
        labels=torch.zeros(74,6,dtype=torch.long)
        labels[:8,0]=1
        labels[8:24,0]=2
        labels[72:,0]=1
        rows=torch.arange(74).float()[:,None]
        t,y,bias=memory.sample(rows,labels)
        self.assertEqual(memory.counts,[8,16])
        self.assertTrue((t[:8]<8).all() and (t[8:]>=8).all() and (t[8:]<24).all())
        self.assertEqual(y.sum(),8)
        self.assertAlmostEqual(bias,-.69314718,places=6)

    def test_order_and_veto(self):
        # A wins over the base, B beats both, C loses to B.
        values=torch.tensor([[.6,.5,.1,.4,-.2,-.5]])
        self.assertEqual(m.tournament(values).argmax(1).item(),1)
        self.assertLess(float(m.tournament(values)[0,0]),0.)
        self.assertLess(float(m.both_parents(values)[0,2]),0.)
        out=dict(gain=torch.zeros(2,6,3),events=torch.zeros(2,6,4),
                 direction=torch.ones(2,6),projection=torch.ones(2,6),
                 proxy=torch.ones(2,6,1,4),clean=torch.tensor([-1.,1.]))
        out['gain'][:,:,1]=1.
        out['events'][:,:,1]=1.
        out['projection'][:,0]=-1.
        out['projection'][:,3:]=-1.
        scores=m.decision_values(out,"CGE47")
        self.assertEqual(m.select("CGE46",scores).tolist(),[2,0])
        self.assertEqual(m.select("CGE47",scores).tolist(),[0,0])

    def test_twin_uses_paired_draws_no_controls_and_all_six_recipes(self):
        t=torch.randn(36,3)
        torch.testing.assert_close(r.motion(torch.cat((t,t,torch.randn(2,3)))),torch.zeros_like(t))
        with self.assertRaises(ValueError):
            r.motion(t)
        model=m.PairGeometry()
        x=torch.randn(74,4,1,2,256)
        out=model(x)
        f=torch.nn.functional.normalize(torch.randn_like(out["features"]),dim=-1)
        ref=torch.nn.functional.normalize(torch.randn_like(out["reference"]),dim=-1)
        targets=x,f,ref,torch.zeros(74,6,dtype=torch.long),torch.zeros(74,6)
        for i,key in enumerate(m.ARMS[::8]):
            loss,details=r.objective(out,targets,key)
            self.assertTrue(loss.isfinite())
            self.assertEqual(float(details[6].detach())>0,i>0)
            self.assertEqual(float(details[7].detach())>0,i>1)
            self.assertEqual(m.config(key)["replay"],i==5)
        loss.backward()
        self.assertTrue(model.response[-1].weight.grad.norm()>0)
        self.assertTrue(model.reference[-1].weight.grad.norm()>0)

    def test_every_group_and_frozen_generator(self):
        self.assertEqual(m.GENERATOR,"NPR40")
        self.assertEqual(len(m.ARMS),48)
        for i,key in enumerate(m.ARMS):
            self.assertEqual(m.first(key),m.ARMS[(i//8)*8])
            self.assertIn(key,m.group(key))
            for side in ("wisig","lora"):
                meta=r.metadata(side,key)
                self.assertIn("/"+side+"/NPR40/",meta["sources"][-1])
                self.assertEqual(meta["reader_seed"],2026092701 if side=="wisig" else 2026092702)
                self.assertFalse(meta["f_updated"] or meta["target_reads"] or meta["U_label_reads"])
