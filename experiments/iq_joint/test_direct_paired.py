import unittest
import torch
import direct_paired as m
import direct_paired_run as r


class DirectPairedTests(unittest.TestCase):
    def test_projection_removes_only_packet_modes(self):
        torch.manual_seed(22)
        z=torch.randn(4,256,dtype=torch.complex64)
        d=torch.stack((z.conj(),z*torch.linspace(-1.,1.,256)),1)
        delta=m.project(z,d)
        self.assertLess(float(delta.norm()/d.norm()),.001)
        novel=m.project(z,torch.randn_like(d))
        self.assertGreater(float(novel.norm()/d.norm()),.8)
        torch.testing.assert_close(m.project(z[:1],d[:1]),delta[:1],rtol=.01,atol=2.e-6)

    def test_four_epochs_and_no_policy_overlap(self):
        for shard in range(8):
            self.assertEqual({r.schedule(True,e,shard) for e in range(4)},
                             {(0,0),(1,0),(2,0),(3,0)})
            self.assertEqual({r.schedule(False,e,shard) for e in range(4)},
                             {(0,0),(0,1),(0,2),(0,3)})
        for side in ("wisig","lora"):
            with self.assertRaises(ValueError):
                r.policy_set(None,None,None,side,[],3)
            for key in m.ARMS:
                k=r.metadata(side,key)
                self.assertIn("/"+side+"/PDV0/",k["sources"][-1])
                self.assertEqual(k['packets'],4800 if m.ARMS.index(key)>=8 else 1200)
                self.assertFalse(k["U_label_reads"] or k["target_reads"] or k["f_updated"])

    def test_true_blank_action_and_four_instruments(self):
        z=torch.randn(5,256,dtype=torch.complex64)
        edit=torch.randn(5,2,256,dtype=torch.complex64)
        raw=-z
        waves=m.choices(z,edit,raw)
        values=torch.zeros(5,5,3)
        for i in range(4):
            torch.testing.assert_close(m.choose(m.ARMS[i],z,waves,values)[0],waves[:,i])
        for i in range(4,8):
            torch.testing.assert_close(m.choose(m.ARMS[i],z,waves,values)[0],z)
        values[:,4,2]=.01
        torch.testing.assert_close(m.choose("DPC63",z,waves,values)[0],raw)

    def test_cluster_calibration_with_constant_score(self):
        class Constant(m.Selector):
            def forward(self,x):
                return torch.zeros(len(x),5,5)
        selector=Constant()
        scene=torch.arange(7).repeat_interleave(torch.tensor([4,4,8,4,4,12,1])).repeat(12)
        ids=torch.arange(12).repeat_interleave(37)
        x=torch.zeros(len(ids),1)
        states=torch.zeros(len(ids),5,dtype=torch.long)
        states[:,0]=torch.where(ids<9,1,2)
        states[:,1]=torch.where(scene==5,1,0)
        pools=r.calibrate(selector,(x,states,ids,scene))
        self.assertEqual(len(pools),5)
        self.assertAlmostEqual(pools[0]['rate'],.5,places=6)
        self.assertAlmostEqual(pools[0]['se'],(.75/11)**.5,places=6)
        self.assertAlmostEqual(pools[1]['rate'],1./7,places=6)
        self.assertAlmostEqual(pools[1]['se'],0.,places=6)
        self.assertEqual(r.monotone([1,0,4],[2,2,4]),[[0,2,1,4],[2,3,4,4]])

    def test_selector_is_packet_local(self):
        torch.manual_seed(10)
        editor=m.Editor()
        for n in (256,8192):
            a=torch.randn(3,n,dtype=torch.complex64)
            y=a+.1*torch.randn_like(a)
            waves,x=editor.observe(y,a,True)
            self.assertEqual(x.shape,(3,688))
            self.assertEqual(waves.shape,(3,5,n))
            torch.testing.assert_close(x[:1],editor.observe(y[:1],a[:1],True)[1],rtol=.002,atol=.0001)
            z=editor.selector(x)
            loss=r.policy_loss(z,torch.zeros(3,5,dtype=torch.long))
            self.assertTrue(loss.isfinite())
            values=editor.selector.lookup(m.expected(z))
            self.assertEqual(len(values),2)
            self.assertEqual(values[0].shape,(3,5))

    def test_aggregate_drift_depends_on_direction(self):
        a=torch.tensor([[1.,-1.],[-1.,1.]]).repeat(3,1)
        z=torch.zeros_like(a)
        label=torch.zeros(6,dtype=torch.long)
        self.assertEqual(float(r.drift(a,z,label)),0.)
        self.assertGreater(float(r.drift(a[:1].expand_as(a),z,label)),0.)
