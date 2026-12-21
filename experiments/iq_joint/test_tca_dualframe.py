import unittest
import torch
import numpy as np
import tca_dualframe_run as r
from predict import modes


class TestDualFrame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(25)

    def test_distinct_id_order(self):
        assigned=np.arange(8*5*165).reshape(8,5,165)
        ids=[r.packet_ids(j,assigned) for j in range(16)]
        self.assertEqual(torch.cat(ids).unique().numel(),4800)
        for j in range(8):
            self.assertTrue(torch.equal(ids[j],r.bank.physical_ids(j,assigned)))

    def test_frozen_replay_and_training(self):
        q=r.q
        class Reader(torch.nn.Module):
            def features(self,x):
                return x.real[:,:32]
            def classify_features(self,x):
                return x[:,:6]
        teacher=r.prev.d.base.build("DGD0","DCR4",256)
        y=torch.randn(52,256,dtype=torch.complex64)
        signals=r.features.targets(teacher,y)
        for k in ("FPA0","FPA11"):
            net=q.DualFrame(256,k,teacher)
            a,cm,info=net.observe(y)
            labels=dict(**signals,y=y,a=a,cm=cm,info=info,teacher_feature=torch.randn(52,32),
                        clean_scores=torch.randn(52,6),teacher_scores=torch.randn(52,6))
            train=[p for p in net.parameters() if p.requires_grad]
            loss,log=q.objective(net,k,torch.nn.Linear(64,128),labels,Reader(),lambda x:x,"wisig")
            loss.backward()
            self.assertTrue(all(t.grad is not None and t.grad.isfinite().all() for t in train))
            self.assertFalse(any(t.grad is not None for t in teacher.parameters()))
            other=q.DualFrame(8192,k)
            self.assertEqual([(n,t.shape) for n,t in net.named_parameters()],
                             [(n,t.shape) for n,t in other.named_parameters()])
            for side,m in (("lora",other),("wisig",net)):
                info=dict(**r.signature(side,k),**r.features.size(m))
                r.validate(side,k,info)
                for edit in (dict(U_label_reads=1),dict(parent_key="OMD2"),dict(target_reads=1),dict(packets=2400)):
                    with self.assertRaises(ValueError):
                        r.validate(side,k,dict(info,**edit))
            rebuilt=q.DualFrame(256,k)
            rebuilt.load_state_dict(net.state_dict(),strict=True)
            torch.testing.assert_close(net.details(y,a,cm,labels["info"])[0],rebuilt(y))

    def test_dependencies(self):
        done=set()
        for name,mode,args,deps,files in r.tasks():
            self.assertTrue(set(deps)<=done)
            if name.endswith("fit-FPA0"):
                self.assertEqual(len(deps),16)
            if mode=="score" and args[-1]!="pairs":
                self.assertEqual(modes(args[-1]),["raw","restored"])
                self.assertIn("predict-",deps[0])
            done.add(name)
        self.assertEqual(len(done),108)
