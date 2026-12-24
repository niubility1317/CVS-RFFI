import unittest
import torch
import repair_guard as q
import repair_guard_run as run
from test_packet_choice import TinyBackbone


class RepairGuardTests(unittest.TestCase):
    def test_raw_does_not_change_both_wrong_and_risks_only_recovered(self):
        prior = torch.tensor([.25,.25,.15,.35])
        terms = q.risks(torch.zeros(3,24),prior)
        torch.testing.assert_close(terms[:,:,0],torch.tensor([[.25,.15,0.]]).expand(3,3))
        torch.testing.assert_close(terms[:,:,1],torch.tensor([[.25,.075,.175]]).expand(3,3))
        self.assertEqual(q.decision(terms,"RPG0",.2).tolist(),[1]*3)
        self.assertEqual(q.decision(terms,"RPG1",.2).tolist(),[0]*3)
        self.assertEqual(q.decision(terms,"RPG2",.2).tolist(),[0]*3)

    def test_only_observed_state_trains_its_conditional_head(self):
        hits = torch.tensor([[False,False],[False,True],[True,False],[True,True]])
        hits = torch.cat((hits,torch.ones(4,5,dtype=torch.bool)),1)
        logits = torch.zeros(4,24,requires_grad=True)
        q.objective(logits,hits,q.rates(hits)).backward()
        active = logits.grad[:,4:].view(4,4,5).abs().sum(-1)>0
        self.assertTrue(torch.equal(active,torch.eye(4,dtype=torch.bool)))
        with self.assertRaises(ValueError):
            q.rates(hits[:3])
        result = run.report(hits,torch.tensor([2,1,1,1]),q.risks(logits.detach(),q.rates(hits)))
        self.assertEqual((result["gain"],result["lost_repair"],result["lost_both"]),(2,1,0))

    def test_protection_has_no_extra_switches_at_a_shared_floor(self):
        torch.manual_seed(3)
        hits = torch.rand(100,7)>.2
        values = q.risks(torch.randn(100,24),torch.tensor([.1,.1,.3,.5]))
        floor = q.threshold(q.utility(values,False),hits)
        neutral = q.decision(values,"RPG1",floor)>0
        protected = q.decision(values,"RPG3",floor)>0
        self.assertFalse((protected & ~neutral).any())
        self.assertLessEqual(int(neutral.sum()),int((~hits[:,0]).sum()))

    def test_deployment_uses_one_packet_and_frozen_proposals(self):
        for n in (256,8192):
            y = torch.randn(3,n,dtype=torch.complex64)
            net = q.Recovery("RPG3",TinyBackbone(),n).eval()
            models = {k:net for k in q.KEYS}
            z,_ = q.grouped(models,y)
            for k in q.KEYS:
                net.key = k
                torch.testing.assert_close(z[k][:1],net(y[:1]),atol=.001,rtol=.001)
            self.assertTrue(all(p.requires_grad==name.startswith("policies.") for name,p in net.named_parameters()))
            with self.assertRaises(ValueError):
                net(y.real)
        self.assertEqual(len(run.tasks()),14)
        with self.assertRaises(ValueError):
            q.group_keys(1)


if __name__=="__main__":
    unittest.main()
