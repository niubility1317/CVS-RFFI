import unittest
import torch
import value_fit as m
import value_fit_run as r


class ValueFitTests(unittest.TestCase):
    def test_source_contract_and_odd_split(self):
        for i,key in enumerate(m.ARMS):
            for side in ("wisig","lora"):
                row=r.metadata(side,key)
                self.assertEqual(row["source_prior"],"AXC"+str(i//20*20+7))
                self.assertEqual(row["source_field"],"CPK"+str(i//20*8))
                self.assertTrue(all('/'+side+'/' in x for x in row["sources"]))
                self.assertFalse(row["U_label_reads"] or row["f_updated"] or row["target_reads"])
                self.assertEqual((row["packets"],row["steps"]),(600,1200 if i%20>=18 else 600))
        with self.assertRaises(ValueError):
            r.split_ids(r.np.zeros((8,5,165),dtype=int))

    def test_rank_and_paired_controls(self):
        x=torch.tensor([[-.3,.2,.4]]).repeat(74,1)
        x[36:72].neg_()
        w=torch.ones(74)
        self.assertLess(r.ordinal(x,x,w),r.ordinal(-x,x,w))
        self.assertLess(r.opposite(x,x,w),r.opposite(-x,x,w))
        self.assertEqual(r.ordinal(x,torch.zeros_like(x),w),0.)
        base=r.opposite(x,x,w)
        w[72:]=float("nan")
        torch.testing.assert_close(base,r.opposite(x,x,w))

    def test_policy_gradient_paths(self):
        prior=torch.tensor([[.1,.4,.2,.3]])
        for i in (6,7,10,11,12,16,17,19):
            x,risk=[torch.zeros(1,3,requires_grad=True) for _ in range(2)]
            cfg=m.config(m.ARMS[i])
            w=r.mix_weights(cfg,prior,x,risk if cfg["veto"] else None)
            if w.requires_grad:
                w[0,0].backward()
            self.assertEqual(x.grad is not None,cfg["value_wave"])
            self.assertEqual(risk.grad is not None,cfg["veto_wave"])
            if cfg["veto"]:
                self.assertGreater(w[0,0],prior[0,0])
            else:
                torch.testing.assert_close(w,prior)

    def test_one_packet_observations(self):
        for length in (256,8192):
            a=torch.randn(2,length,dtype=torch.complex64)
            p,d=.01*a,.02*a.conj()
            basis=torch.stack((a,a.conj()),1)
            one=m.detail((None,None,None,basis[:1]),a[:1],(p[:1],d[:1]))
            batch=m.detail((None,None,None,basis),a,(p,d))
            for x,y in zip(one,batch,strict=True):
                self.assertEqual(x.shape,(1,3,9,256))
                torch.testing.assert_close(x,y[:1],atol=.0001,rtol=.0001)
