import unittest
import torch
import path_contrast as m
import path_contrast_run as r


class PathContrastTests(unittest.TestCase):
    def test_source_and_readout_contract(self):
        for i,key in enumerate(m.ARMS):
            for side in ("wisig","lora"):
                z=r.metadata(side,key)
                self.assertEqual(z["source_prior"],"AXC"+str(i//20*20+7))
                self.assertTrue(all("/"+side+"/" in f for f in z["sources"]))
                self.assertEqual(z["steps"],1200 if i%20 in (10,18,19) else 600)
                self.assertEqual(z["calibration_packets"],600 if i%20>=11 else 0)
                self.assertFalse(z["target_reads"] or z["U_label_reads"] or z["f_updated"])
                base=m.config(m.ARMS[z["source_index"]])
                for k in ("replay","impact","transition","matched","draws"):
                    self.assertEqual(base[k],z[k])

    def test_same_action_different_packet_and_scene(self):
        hit=torch.tensor([[False,True,False],[True,False,True],[True,True,False]])
        score=torch.tensor([[0.,.8,-.3],[0.,-.6,.1],[0.,.6,-.6]])
        packet=torch.tensor([7,8,9])
        scene=torch.tensor([1,1,2])
        loss,n=r.within_loss(score,hit,packet,scene,True)
        self.assertEqual(n,1)
        self.assertLess(loss,r.within_loss(-score,hit,packet,scene,True)[0])
        self.assertEqual(r.within_loss(score,hit,packet*0,scene,True)[1],0)
        self.assertEqual(r.within_loss(score,hit,packet,torch.arange(3),True)[1],0)

    def test_replay_and_scene_preservation(self):
        ids=torch.zeros(5,36,4,dtype=torch.long)
        ids[:,:,0]=torch.arange(180).view(5,36)
        ids[:,:,3]=ids[:,:,0]%6
        hit=torch.zeros(370,9,dtype=torch.bool)
        hit[::2,1]=True
        hit[::2,0]=False
        hit[1::2,0]=True
        ids[:,:,3]=(ids[:,:,0]//2)%6
        plans,stats=r.replay_plan(hit,ids,31)
        self.assertEqual(stats["scene"]["extra_scenes"],stats["event"]["extra_scenes"])
        for key in m.ARMS:
            plan=plans[m.config(key)["replay"]]
            self.assertEqual(plan.shape,(5,98))
            torch.testing.assert_close(plan[:,:48]+36,plan[:,48:96])
            self.assertTrue((plan[:,:48]%74<36).all())
        extras=plans["targeted"][:,36:48]
        self.assertTrue(hit[extras[:,:6],1].all())
        self.assertTrue(hit[extras[:,6:],0].all())
        self.assertEqual(stats["targeted"]["strata"],6)

    def test_frequency_calibration_and_empty_strata(self):
        hit=torch.zeros(200,9,dtype=torch.bool)
        hit[:25,1]=True
        hit[-10:,0]=True
        hit[-10:,2:]=True
        features=torch.zeros(200,8,2)
        cal=r.logistic_fit(features,hit)
        self.assertTrue(cal.isfinite().all())
        weights=m.read_scores(torch.zeros(2,9),features[:2],m.config("PXC11"),cal)
        self.assertGreater(weights[0,1],0.)
        torch.testing.assert_close(weights[:,2:],torch.zeros_like(weights[:,2:]))
        self.assertEqual(m.select_index(weights,m.config("PXC11")).tolist(),[1,1])

    def test_guard_and_single_observation(self):
        coeff=torch.zeros(4,8,2)
        coeff[1:3].fill_(1.)
        signal=torch.zeros(4,8,2)
        signal[0,2,1]=.12
        score=torch.zeros(4,9)
        normal=m.read_scores(score,signal,m.config("PXC18"),coeff)
        strict=m.read_scores(score,signal,m.config("PXC19"),coeff)
        self.assertEqual(normal[0].argmax(),3)
        self.assertEqual(strict[0].argmax(),0)
        torch.testing.assert_close(normal[:1],m.read_scores(score[:1],signal[:1],m.config("PXC18"),coeff))
