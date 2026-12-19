import copy
import unittest
import torch
import reward_field as m
import reward_field_run as r


class RewardFieldTests(unittest.TestCase):
    def test_conflict_signs_and_parallel_labels(self):
        base=torch.tensor([[8.,0.,-2.],[0.,6.,-2.]])
        clean=torch.tensor([[0.,6.,-2.],[0.,6.,-2.]])
        changed=torch.tensor([[0.,6.,-2.],[8.,0.,-2.]])
        proposals=torch.stack((changed,base,base),1)
        y,_,fix,harm=r.targets(base,proposals,clean,torch.tensor([.1,.1]),clean.softmax(1))
        self.assertTrue(fix[0,0] and harm[1,0])
        self.assertLess(y[0,2,0],0)
        self.assertTrue((y[0,[0,1,3,4,5,6,7],0]>0).all())
        self.assertTrue((y[1,:,0]<0).all())
        torch.testing.assert_close(y[:,:,1:],torch.zeros_like(y[:,:,1:]))
        torch.testing.assert_close(y[:,5],y[:,7])
        self.assertTrue(y.abs().max()<=1)

    def test_other_half_excludes_current_noise(self):
        z=torch.randn(4,2,2700,6)
        q=dict(epochs=[(None,None,x) for x in z])
        a=r.independent(q)
        z[:,0,:,2]+=4.
        b=r.independent(q)
        self.assertTrue(torch.equal(a[0],b[0]))
        self.assertFalse(torch.equal(a[1],b[1]))
        with self.assertRaises(ValueError):
            r.independent(dict(epochs=q["epochs"][:3]))

    def test_consensus_and_class_support(self):
        x=torch.randn(14,10)
        for j in range(10):
            torch.testing.assert_close(r.soft_support(x)[:,j],r.support(x,torch.full((14,),j)))
        same=x[:,None].expand(-1,3,-1)
        self.assertLess(float(r.drift_cost(torch.rand(14,2),x,same)),1.e-6)
        self.assertGreater(r.drift_cost(torch.ones(14,2),x,same.flip(-1)),0)

    def test_policy_independence_and_generator_identity(self):
        torch.manual_seed(42)
        old=torch.nn.Module()
        old.editor=m.old.Editor(True).eval()
        with torch.no_grad():
            old.editor.taps.weight.normal_(std=.05)
            old.editor.return_path[-1].weight.normal_(std=.05)
            x=torch.randn(4,256,dtype=torch.complex64)
            a=x+.4*torch.randn_like(x)
            expected=old.editor(x,a)[0]
        parent=m.strip_controls(old)
        delta,inputs,*_=parent.editor.components(x,a)
        torch.testing.assert_close(delta,expected)
        self.assertEqual(inputs.shape,(4,480))
        p=m.Policy()
        torch.testing.assert_close(p(inputs[:1]),p(inputs)[:1],atol=.00001,rtol=.001)
        heads=torch.nn.ModuleList([p,copy.deepcopy(p)])
        before=heads[1](inputs).detach()
        opt=torch.optim.SGD(heads.parameters(),lr=.01)
        heads[0](inputs).sum().backward()
        opt.step()
        torch.testing.assert_close(heads[1](inputs),before)
        self.assertFalse(torch.equal(heads[0](inputs),before))
        self.assertFalse(any(t.requires_grad for t in parent.parameters()))

    def test_side_and_group_exclusions(self):
        self.assertEqual(m.generator("RFD47"),"IDR25")
        self.assertEqual(m.first("RFD17"),"RFD16")
        with self.assertRaises(ValueError):
            m.first("IDR25")
        with self.assertRaises(ValueError):
            r.run("train","invalid","RFD0")
        with self.assertRaises(ValueError):
            r.run("train","wisig","RFD1")
