import unittest
from unittest.mock import patch

import torch
import sfx5_mobile as m
import sfx5_mobile_run as r
from predict import modes


class CompactTest(unittest.TestCase):
    def test_identical_topology_and_state_ceiling(self):
        def layout(model):
            return ([(k,type(v)) for k,v in model.named_modules()],
                    [(k,tuple(p.shape)) for k,p in model.named_parameters()])
        for k in ("SMD2","SMD3"):
            short,long = [m.Mobile(k,n) for n in (256,8192)]
            self.assertEqual(layout(short),layout(long))
            for n,net in zip((256,8192),(short,long)):
                self.assertLess(m.size(net)["real_scalars"],1000000)
                wave = torch.randn(2,n,dtype=torch.complex64)
                with torch.no_grad():
                    out = net(wave)
                    self.assertEqual(out.shape,wave.shape)
                    torch.testing.assert_close(out[:1],net(wave[:1]),atol=.001,rtol=.001)

    def test_teacher_distillation_gradients(self):
        teacher = m.old.build("SFX5",256)
        signal = torch.randn(5,256,dtype=torch.complex64)
        with patch.object(torch.Tensor,"cuda",lambda t:t):
            g = r.activation_moments(teacher,signal)
        batch = dict(y=signal,clean=signal,**m.targets(teacher,signal))
        model = m.initialize(teacher,"SMD2",256,g)
        aux = torch.nn.Linear(64,128)
        loss,_ = m.loss(model,"SMD2",aux,batch,None,None,"wisig",False)
        loss.backward()
        for p in (model.corrections.weight,model.encoder.decode[-1].weight,aux.weight):
            self.assertTrue(p.grad.isfinite().all() and p.grad.norm()>0)
        self.assertFalse(any(p.grad is not None for p in teacher.parameters()))

    def test_noise_pairs_and_stage_graph(self):
        draws = list(r.batches(torch.Generator().manual_seed(42)))
        ids = torch.cat([x for x,_ in draws])
        self.assertEqual(len(ids.unique()),3900)
        for x,c in draws:
            self.assertTrue(torch.equal(x[:24]+1800,x[24:48]))
            self.assertTrue(torch.equal(x[:24]//6,c[:24]))
            self.assertTrue(torch.equal(c[:24],c[24:48]))
            self.assertTrue(torch.equal(x[48:]-3600,c[48:]))
        jobs = r.tasks()
        done = set()
        for _ in jobs:
            done.update(name for name,_,_,deps,_ in jobs if set(deps)<=done)
        self.assertEqual(len(done),28)
        for name,stage,(_,side,k),deps,paths in jobs:
            self.assertTrue(all(r.ROOT/side in p.parents for p in paths))
            if stage=="score" and k!="pairs":
                self.assertEqual(deps,[side+"-predict-"+k])

    def test_contract_and_export(self):
        for k in m.KEYS:
            self.assertEqual(modes(k),["raw","restored"])
            meta = dict(**r.signature("wisig",k),**m.size(m.Mobile(k,256)))
            r.validate("wisig",k,meta)
            for field,v in (("side","lora"),("parent","other"),("U_label_reads",1),
                            ("target_reads",1),("f_updated",True),("steps",2999),
                            ("parameters",1000000),("real_scalars",1000000)):
                with self.assertRaises(ValueError):
                    r.validate("wisig",k,dict(meta,**{field:v}))
