import copy
import unittest
import torch
import sfx5_asym as a
import sfx5_asym_run as run
from predict import modes


class AsymTest(unittest.TestCase):
    def test_same_graph_for_both_lengths(self):
        for k in a.KEYS[::3]:
            l,u = [a.skeleton(k,n) for n in (256,8192)]
            def signature(m):
                return ([(name,type(v)) for name,v in m.named_modules()],
                        [(name,tuple(p.shape)) for name,p in m.named_parameters()])
            self.assertEqual(signature(l),signature(u))
            self.assertEqual(len(list(a.layers(l))),115)
            self.assertEqual(run.stats(u)["parameters"],run.PARAMS[a.CONFIG[k][0]])

    def test_conditional_compensation(self):
        x = torch.randn(80,6,dtype=torch.float64)
        x[:,3] = x[:,0]*.5+1
        design = torch.nn.functional.pad(x,(0,1),value=1.)
        w = torch.eye(6,dtype=torch.float64)
        ids,fit = a.selection(design.T@design,w,4,7,1)
        self.assertEqual(ids[-1],5)
        prediction = x[:,ids]@fit[:,:-1].T+fit[:,-1]
        self.assertLess((prediction-x).abs().max(),.001)

    def test_real_graph_and_group_gradients(self):
        y = torch.randn(3,256,dtype=torch.complex64)
        parent = a.m.Original("LCD6",256).eval().requires_grad_(False)
        teacher = a.m.build("SFX5",256,parent)
        d = run.r.extract(run.r.context(parent)[0],y)
        grams = a.collect(teacher,[y,y*2])
        net = a.prune(copy.deepcopy(teacher),"max",grams)
        with torch.no_grad():
            self.assertTrue(net(y).isfinite().all())
        weights = a.train_layers(net,"max")
        loss,log = a.front_loss(a.core(net),a.core(teacher),torch.nn.Linear(128,480),d,"max")
        loss.backward()
        self.assertTrue(all(v.grad is not None and v.grad.isfinite().all() for v in weights))
        self.assertTrue(all(v.grad is None for v in teacher.parameters()))
        self.assertEqual(len(log),7)

    def test_reject_cross_stage_and_label_reads(self):
        for k in a.KEYS:
            self.assertEqual(modes(k),["raw","restored"])
            info = run.signature("wisig",k)
            info["parameters"] = run.PARAMS[info["budget"]]
            run.validate("wisig",k,info)
            for name,val in (("side","lora"),("steps",-1),("budget","other"),("widths",[]),
                             ("target_reads",1),("U_label_reads",1),("f_updated",True)):
                with self.assertRaises(ValueError):
                    run.validate("wisig",k,dict(info,**{name:val}))

    def test_only_frozen_predictions_can_score(self):
        jobs = run.tasks()
        self.assertEqual(len(jobs),40)
        self.assertEqual(len({t[0] for t in jobs}),len(jobs))
        complete = set()
        for _ in range(len(jobs)):
            complete.update(name for name,_,_,deps,_ in jobs if set(deps)<=complete)
        self.assertEqual(complete,{t[0] for t in jobs})
        for name,mode,args,deps,outputs in jobs:
            _,side,k = args
            self.assertTrue(all(run.ROOT/side in x.parents for x in outputs))
            if mode in ("fit","predict"):
                self.assertNotIn(k,a.KEYS[::3])
            if mode=="fit" and a.CONFIG[k][1]==1:
                self.assertEqual(deps,[side+"-prepare"])
                self.assertTrue(run.signature(side,k)["parent"].startswith(str(run.ORIGINAL)))
            if mode=="score":
                self.assertEqual(deps,[side+"-predict-"+k] if k!="pairs"
                                 else [side+"-score-"+q for i,q in enumerate(a.KEYS) if i%3])
