import unittest
import torch
import event_replay as m
import event_replay_run as r


class ReplayTests(unittest.TestCase):
    def test_same_source_and_budget(self):
        for i,key in enumerate(m.ARMS):
            for side in ("wisig","lora"):
                row=r.metadata(side,key)
                self.assertEqual(row["source_prior"],"AXC"+str(i//20*20+7))
                self.assertEqual(row["origin"],"ERP"+str(i//20*20))
                self.assertEqual(row["choices"],9)
                self.assertEqual(row["batch"],74 if i%20 in (0,1,3,4) else 98)
                self.assertEqual(row["steps"],1200 if i%20>=18 else 600)
                self.assertFalse(row["U_label_reads"] or row["target_reads"] or row["f_updated"])
                self.assertTrue(all('/'+side+'/' in p for p in row["sources"]))

    def test_sample_both_twins_but_never_controls(self):
        ids=torch.zeros(2,36,4,dtype=torch.long)
        ids[:,:,0]=torch.arange(72).view(2,36)
        hit=torch.zeros(148,9,dtype=torch.bool)
        hit[36,2]=True
        hit[79,0]=True
        hit[72,0]=True
        hit[147,3]=True
        plans,summary=r.replay_plan(hit,ids,11)
        self.assertEqual({m.config(key)["replay"] for key in m.ARMS},set(plans))
        self.assertEqual(m.config("ERP2")["replay"],m.config("ERP6")["replay"])
        self.assertEqual(summary["event"]["extra_packets"],2)
        self.assertEqual(summary["event"]["extra_rescue"],12)
        self.assertEqual(summary["event"]["extra_harm"],12)
        for mode,plan in plans.items():
            n=36 if mode=="none" else 48
            torch.testing.assert_close(plan[:,:n]+36,plan[:,n:2*n])
            self.assertTrue((plan[:,:n]%74<36).all())
            torch.testing.assert_close(plan[:,-2:],torch.tensor([[72,73],[146,147]]))
        self.assertTrue((plans["event"][:,36:42]==0).all())
        self.assertTrue((plans["event"][:,42:48]==79).all())
        with self.assertRaises(ValueError):
            r.replay_plan(torch.zeros_like(hit),ids,11)

    def test_antisymmetry_and_event_gradient(self):
        x=torch.tensor([[.04,.02,.1]],requires_grad=True)
        pair=m.edge(x)
        torch.testing.assert_close(pair,-pair.transpose(1,2))
        hit=torch.tensor([[False,True,False]])
        rank,_=r.pair_loss(x,hit,x.detach(),torch.ones(1))
        rank.backward()
        self.assertTrue(x.grad[0,1]<0 and (x.grad[0,[0,2]]>0).all())

    def test_single_wave_and_endpoints(self):
        for n in (256,8192):
            a=torch.randn(3,n,dtype=torch.complex64)
            change=.01*a.conj()
            aligned=torch.randn_like(a)
            waves=m.paths(a,change,aligned)
            torch.testing.assert_close(waves[:,0],a+change)
            torch.testing.assert_close(waves[:,1],a)
            torch.testing.assert_close(waves[:,-1],a+m.old.rms(a)*aligned)
            q=m.describe(waves,None,None)[2]
            self.assertEqual(q.shape,(3,9,16,19))
            torch.testing.assert_close(q[:1],m.describe(waves[:1],None,None)[2],atol=.0001,rtol=.0001)
            idx=torch.tensor([[1,2,9]]).T.expand(-1,20)
            actual,_=m.choose("ERP159",a,waves,idx)
            torch.testing.assert_close(actual,waves[[0,1,2],[0,1,8]])

    def test_scope_and_retention(self):
        score=torch.zeros(2,9)
        score[:,8]=.9
        score[1,2]=.1
        self.assertEqual(m.select_index(score,m.config("ERP1")).tolist(),[0,2])
        self.assertEqual(m.select_index(score,m.config("ERP6")).tolist(),[8,8])
        self.assertEqual(m.select_index(score*.1,m.config("ERP19")).tolist(),[0,0])
