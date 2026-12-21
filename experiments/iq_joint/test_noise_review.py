import unittest
import torch
import noise_review as m
import noise_review_run as r


class NoiseReviewTests(unittest.TestCase):
    def test_configuration_and_parents(self):
        for i,key in enumerate(m.ARMS):
            for side in ("wisig","lora"):
                z=r.metadata(side,key)
                self.assertEqual(z["source_policy"],"PXC"+str(20*(i//20)+10))
                self.assertEqual(z["source_prior"],"AXC"+str(20*(i//20)+7))
                self.assertEqual(z["steps"],0 if i%20<10 else 1200 if i%20 in (16,17,19) else 600)
                self.assertTrue(all("/"+side+"/" in p for p in z["sources"]))
                self.assertFalse(z["U_label_reads"] or z["target_reads"] or z["f_updated"])
                for flag in ("replay","local","noise_target","impact","draws"):
                    self.assertEqual(z[flag],m.config(m.ARMS[z["source_index"]])[flag])

    def test_same_direction_different_power(self):
        s=torch.randn(6,256,dtype=torch.complex64)
        y=s+torch.randn_like(s)*.1
        a,b=r.noise_draws(s,y,2*torch.randn_like(s))
        torch.testing.assert_close(r.rms(a-s),r.rms(y-s))
        torch.testing.assert_close((a-s)/r.rms(a-s),(b-s)/r.rms(b-s),atol=.00003,rtol=.0001)
        self.assertGreater(float(r.rms(b-s).mean()),1.3*float(r.rms(y-s).mean()))

    def test_family_and_shrinkage(self):
        evidence=torch.randn(240,8,2)
        hit=torch.rand(240,9)>.4
        fit=r.family_fit(evidence,hit)
        self.assertEqual(fit.shape,(4,8,2))
        torch.testing.assert_close(fit[:,0],fit[:,3])
        torch.testing.assert_close(fit[:,4],fit[:,7])
        self.assertFalse(torch.equal(fit[:,3],fit[:,4]))
        local=torch.ones(2,8,2)
        x=m.shrinkage(local,0.*local,torch.arange(8)*80.)
        torch.testing.assert_close(x[:,0],torch.zeros_like(x[:,0]))
        torch.testing.assert_close(x[:,1],torch.full_like(x[:,1],.5))

    def test_veto_and_top_two(self):
        p=torch.tensor([[.9,.8,.7,-.01]])
        candidate=torch.tensor([[[1.,.2],[1.,.54],[1.,.99],[1.,.99]]])
        def choose(k,g):
            return torch.nn.functional.pad(m.veto(p,candidate,k,g),(1,0)).argmax(1).item()
        self.assertEqual(choose(1,0.),0)
        self.assertEqual(choose(2,0.),2)
        self.assertEqual(choose(2,.1),0)
        self.assertEqual(choose(3,.1),3)
        self.assertTrue((m.veto(-p.abs(),candidate,4,0.)<=0).all())

    def test_matching_heads_and_single_packet(self):
        obs=(torch.randn(3,8,14),torch.randn(3,16,64),torch.randn(3,8,16,19))
        proposals=torch.rand(3,10,8)
        t=m.Verify()
        import copy
        for i in range(20):
            head=copy.deepcopy(t).specialize(i).eval()
            pred=head((proposals,obs))[0]
            self.assertEqual(pred.shape,(3,9))
            torch.testing.assert_close(pred[:1],head((proposals[:1],tuple(x[:1] for x in obs)))[0])
            self.assertTrue((pred[:,0]==0).all())
            if i>=17:
                head.load_state_dict(copy.deepcopy(t).specialize(m.BASE[i]).state_dict(),strict=True)

    def test_branch_prediction_is_on_teacher_scale(self):
        class PerfectBranch:
            cfg=m.config("NRC15")
            def predict(self,obs):
                return torch.zeros(74,8,2),torch.zeros(74,4,16),torch.full((74,8,4),.98)
        sample=(None,None,None,torch.ones(74,9,dtype=torch.bool),torch.zeros(74,9),
                torch.ones(74),torch.full((74,9,4),.98),torch.zeros(74,4,16),torch.ones(74,8))
        _,log=r.loss_for(PerfectBranch(),sample)
        self.assertEqual(log[r.FIELDS.index("impact")],0.)
