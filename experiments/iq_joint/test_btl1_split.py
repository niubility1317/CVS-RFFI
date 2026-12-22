import unittest
from unittest.mock import patch
import torch

import btl1_split_run as r


class TestSplit(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(961)

    @torch.no_grad()
    def test_native_single_and_shared(self):
        for group,n in ((1,256),(7,8192)):
            keys = r.q.group_keys(group)
            tag = r.q.CONFIG[keys[0]][0]
            origin = r.q.base.Student(tag,n).eval()
            origin.core.frame.fit(torch.randn(64,n,dtype=torch.complex64)/n**.5,torch.ones(64))
            origin.core.read.weight.normal_(std=.01)
            x = torch.randn(2,n,dtype=torch.complex64)
            models = {k:r.q.SplitStudent(k,n).eval() for k in keys}
            for m in models.values():
                m.load_state_dict(origin.state_dict(),strict=True)
                self.assertEqual(r.size(m),r.size(origin))
                self.assertLess(r.size(m)["real_scalars"],1000000)
            y = r.q.grouped(models,x)
            out,obs,z,_,_ = origin.run(x,*origin.core.observe(x))
            torch.testing.assert_close(origin(x),r.q.apply((out,obs,z,None,None),(tag,1.,1.)))
            for k,m in models.items():
                _,a,b = r.q.CONFIG[k]
                torch.testing.assert_close(y[k],(1.-a)*obs+(a-b)*z+b*out)
                torch.testing.assert_close(y[k][:1],m(x[:1]),atol=.001,rtol=.001)
            with self.assertRaises(ValueError):
                r.q.grouped(dict(models,BDS0=r.q.SplitStudent("BDS0",n)),x)

    def test_matrix_and_scope(self):
        tasks = r.tasks()
        self.assertEqual(len({t[0] for t in tasks}),132)
        self.assertEqual(len(set(r.q.CONFIG.values())),48)
        self.assertTrue(all(f.is_relative_to(r.ROOT) for t in tasks for f in t[4]))
        for s in r.b.SIDES:
            for g in range(8):
                keys = r.q.group_keys(g)
                self.assertEqual([t[2][2] for t in tasks if t[3]==[s+"-predict-G"+str(g)]],list(keys))
                k = keys[0]
                tag = r.q.CONFIG[k][0]
                src = r.prior.ROOT/s/tag
                m = dict(r.prior.signature(s,tag),parameters=467835,real_scalars=619995,file_bytes=2)
                obj = dict(m,key=k,recipe=list(r.q.CONFIG[k]),frozen_fit=str(src/"final.pt"),new_steps=0)
                with patch.object(r,"inherited",return_value=(src,m)):
                    r.validate(s,k,obj)
                    for err in (dict(steps=1),dict(U_label_reads=1),dict(target_reads=1),
                                dict(recipe=[]),dict(parent_key="BLR5"),dict(frozen_fit="bad"),
                                dict(f_updated=True),dict(new_steps=1),dict(side="none")):
                        with self.assertRaises(ValueError):
                            r.validate(s,k,dict(obj,**err))
