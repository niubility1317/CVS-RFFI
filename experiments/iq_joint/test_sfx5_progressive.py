import copy
import unittest
from unittest.mock import patch

import torch
import sfx5_progressive as p
import sfx5_progressive_run as r
from sfx5_observation import Observer
from predict import modes


class ProgressiveTest(unittest.TestCase):
    def test_nested_rebuild(self):
        y = torch.randn(3,256,dtype=torch.complex64)
        model = Observer("OMD2").eval().requires_grad_(False)
        for level,k in enumerate(("PKD0","PKD1","PKD2"),1):
            teacher = model
            g = p.moments(teacher,level,[y])
            model = p.reduce(copy.deepcopy(teacher),level,g)
            rebuilt = p.skeleton(k)
            rebuilt.load_state_dict(model.state_dict(),strict=True)
            self.assertEqual(r.size(model)["parameters"],r.WIDTH[level-1])
            with torch.no_grad():
                torch.testing.assert_close(model(y),rebuilt(y))
            if level==3:
                params = p.trainable(model)
                loss,_ = p.objective(model,teacher,"wisig",None,None,y,y,y)
                loss.backward()
                self.assertTrue(all(q.grad is not None and q.grad.isfinite().all() for q in params))
                self.assertFalse(any(a.grad is not None for a in teacher.parameters()))
                with torch.no_grad():
                    v = torch.randn(2,8192,dtype=torch.complex64)
                    torch.testing.assert_close(model(v)[:1],model(v[:1]),atol=.001,rtol=.001)

    def test_identical_sections(self):
        seen = {i:[] for i in range(8)}
        for step in range(3):
            for j,rows in r.groups(step):
                for ix,clean in rows:
                    for group,labels in r.microbatches(ix,clean):
                        self.assertTrue(torch.equal(group[:6]+1800,group[6:12]))
                        self.assertTrue(torch.equal(group[:6]//6,labels[:6]))
                        self.assertTrue(torch.equal(group[12:]-3600,labels[12:]))
                        seen[j].extend(group.tolist())
        self.assertTrue(all(sorted(rows)==list(range(3900)) for rows in seen.values()))

    def test_task_graph(self):
        tasks = r.tasks()
        done = set()
        for _ in tasks:
            done.update(row[0] for row in tasks if set(row[3])<=done)
        self.assertEqual(len(done),58)
        for name,stage,(_,side,k),deps,files in tasks:
            if stage=="score" and k!="pairs":
                self.assertEqual(deps,[side+"-predict-"+k])
            if stage=="fit":
                self.assertEqual(modes(k),["raw","restored"])
                parent,level,_,_ = p.CONFIG[k]
                if parent!="OMD2":
                    self.assertEqual(deps,[side+"-fit-"+parent])
                meta = dict(**r.signature(side,k),parameters=r.WIDTH[level-1],real_scalars=999999)
                r.validate(side,k,meta)
                for key,v in (("target_reads",1),("steps",-1),("parent","other"),("U_label_reads",1)):
                    with self.assertRaises(ValueError):
                        r.validate(side,k,dict(meta,**{key:v}))

    def test_reserve_memory_before_first_allocation(self):
        from types import SimpleNamespace
        job = ("wisig-predict-PKD0","predict",["predict","wisig","PKD0"],[],[])
        busy = {"wisig-predict-PKD4":(SimpleNamespace(pid=9),0,None,None)}
        with patch.object(r.subprocess,"check_output",side_effect=["9, 100","0, 4000, 10\n1, 3000, 50"]):
            self.assertEqual(r.gpu_choices(job,busy),[1])
        with patch.object(r.subprocess,"check_output",side_effect=["9, 2300","0, 4000, 10\n1, 1000, 50"]):
            self.assertEqual(r.gpu_choices(job,busy),[0])
