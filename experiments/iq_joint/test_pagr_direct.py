import unittest
from unittest.mock import patch
import torch
import pagr_direct_run as r
from predict import modes, SCREEN_ARMS


class DirectTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(141)
        torch.set_num_threads(2)

    def test_complete_matrix_and_dependencies(self):
        rows = r.tasks()
        by_key = {t[0]:t for t in rows}
        self.assertEqual(len(by_key),len(rows))
        self.assertEqual(len(rows),314)
        self.assertEqual(len({str(f) for row in rows for f in row[4]}),sum(len(row[4]) for row in rows))
        self.assertTrue(all(dep in by_key for row in rows for dep in row[3]))
        for i,(k,(c,*_)) in enumerate(r.q.CONFIG.items()):
            self.assertEqual(modes(k),["raw","restored"])
            self.assertIn(k,SCREEN_ARMS)
            for side in r.b.SIDES:
                prefix = side+"-"
                name = r.q.FITS[c][0]
                self.assertEqual(by_key[prefix+"fit-"+c][3],[prefix+f"fit-{name}_{j}" for j in range(16)])
                g = "G"+str(i//6)
                self.assertEqual(by_key[prefix+"fit-"+g][3],[prefix+"fit-"+c])
                self.assertEqual(by_key[prefix+"predict-"+g][3],[prefix+"fit-"+g])
                self.assertEqual(by_key[prefix+"score-"+k][3],[prefix+"predict-"+g])

    def test_independent_teachers_and_exports(self):
        for side,n in r.b.N.items():
            for g in (0,1,2):
                items = r.q.group_keys(g)
                models = {k:r.q.Direct(k,n).eval() for k in items[:2]}
                first = models[items[0]]
                with torch.no_grad():
                    first.core.frame.fit(torch.randn(64,n,dtype=torch.complex64)/n**.5,torch.ones(64))
                    first.adjust.weight.normal_(std=.025)
                    first.core.read.weight.normal_(std=.01)
                    models[items[1]].load_state_dict(first.state_dict(),strict=True)
                    y = torch.randn(2,n,dtype=torch.complex64)
                    out = r.q.grouped(models,y)
                    for k,m in models.items():
                        torch.testing.assert_close(out[k],m(y))
                        self.assertEqual(r.size(m)["parameters"],559019)
                        meta = dict(r.signature(side,k),**r.size(m),new_steps=0,calibration_count=62400,
                                    frozen_fit=str(r.ROOT/side/r.q.CONFIG[k][0]/"final.pt"))
                        r.validate(side,k,meta)
                        for bad in (dict(parent_key="BAG42"),dict(parent_key="BTL1"),dict(target_reads=1),
                                    dict(U_label_reads=1),dict(steps=2400),dict(calibration_count=1),
                                    dict(new_steps=1),dict(center="wrong"),dict(f_updated=True)):
                            with self.assertRaises(ValueError):
                                r.validate(side,k,dict(meta,**bad))
                with self.assertRaises(ValueError):
                    r.q.grouped({items[0]:first,"PGD71":r.q.Direct("PGD71",n)},y)

    def test_objectives(self):
        y = torch.randn(52,256,dtype=torch.complex64)
        def reader(model,z,side):
            return z.real[:,:6],z.imag[:,:16]
        data = dict(y=y,initial=y*.9,observation=y*.8,tc=.82*y,anchor=.83*y,final=.87*y,
                    logit=torch.randn(52,2),features=torch.randn(52,16,128),
                    teacher_feature=torch.randn(52,16),teacher_scores=torch.randn(52,6),
                    clean_scores=torch.eye(6)[torch.arange(52)%6]*8)
        for center in ("C0","C4","C8","C9"):
            net = r.q.base.Student("BLR22",256)
            net.core.frame.fit(torch.randn(64,256,dtype=y.dtype)/16,torch.ones(64))
            early,late = r.q.groups(net)
            with patch.object(r.b,"forward",side_effect=reader):
                _,log = r.q.accumulate(net,center,torch.nn.Linear(64,128),data,None,lambda x:x,"wisig",1.)
            self.assertTrue(log.isfinite().all())
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in early+late))
