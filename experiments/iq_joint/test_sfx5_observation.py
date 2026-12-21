import unittest

import torch
import sfx5_observation as o
import sfx5_observation_run as r
from predict import modes


class ObservationTest(unittest.TestCase):
    def test_native_forward_and_state(self):
        for k in ("OMD2","OMD3"):
            net = o.Observer(k)
            self.assertLess(o.m.size(net)["real_scalars"],1000000)
            for n in (256,8192):
                y = torch.randn(2,n,dtype=torch.complex64)
                with torch.no_grad():
                    z = net(y)
                    self.assertEqual(z.shape,y.shape)
                    torch.testing.assert_close(z[:1],net(y[:1]),rtol=.001,atol=.001)

    def test_pruned_distillation_and_zero_initialization(self):
        y = torch.randn(3,256,dtype=torch.complex64)
        teacher = o.m.old.build("SFX5",256)
        source = o.m.core(teacher).tc.prior.base
        batch = dict(y=y,clean=y,**o.m.targets(teacher,y))
        net = o.Observer("OMD2",source)
        first,late,aux = o.trainable(net,True)
        with torch.no_grad():
            original = source.context.kernel.up
            hook = original.register_forward_hook(lambda m,x,y:torch.zeros_like(y))
            try:
                torch.testing.assert_close(net(y),source(y),atol=.001,rtol=.001)
            finally:
                hook.remove()
        loss,log = o.objective(net,"OMD2",aux,batch,None,None,"wisig",False,source.context.kernel)
        loss.backward()
        self.assertTrue(log.isfinite().all())
        self.assertGreater(net.base.context.kernel.up.weight.grad.norm(),0)
        self.assertGreater(net.corrections.weight.grad.norm(),0)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_dependencies_and_inheritance(self):
        tasks = r.tasks()
        done = set()
        for _ in tasks:
            done.update(x[0] for x in tasks if set(x[3])<=done)
        self.assertEqual(len(done),28)
        for k in o.KEYS:
            self.assertEqual(modes(k),["raw","restored"])
            row = dict(**r.signature("lora",k),**o.m.size(o.Observer(k)))
            r.validate("lora",k,row)
            for name,v in (("side","wisig"),("parent","other"),("target_reads",1),
                           ("U_label_reads",1),("steps",2999),("real_scalars",1000000)):
                with self.assertRaises(ValueError):
                    r.validate("lora",k,dict(row,**{name:v}))
        for name,stage,(_,side,k),deps,paths in tasks:
            if stage=="score" and k!="pairs":
                self.assertEqual(deps,[side+"-predict-"+k])
