import copy
import unittest
import torch

import sfx5_guard as previous
import sfx5_directions as a
import sfx5_directions_run as r
from predict import modes


class DirectionTest(unittest.TestCase):
    def test_original_and_grouped_replay(self):
        torch.manual_seed(80)
        y = torch.randn(4,256,dtype=torch.complex64)
        parent = previous.skeleton("DCP3",256)
        model = a.inactive(copy.deepcopy(parent))
        torch.testing.assert_close(model(y),parent(y),atol=.001,rtol=.001)
        z = a.prefix(model,y)
        for key in ("DGD0","DGD4","DGD9"):
            child = copy.deepcopy(model)
            a.distill(child,key,y,z)
            replay = a.build("DCP3",key,256)
            replay.load_state_dict(child.state_dict(),strict=True)
            torch.testing.assert_close(a.finish(replay,z,y),replay(y))
            self.assertEqual(r.stats(replay)["parameters"],r.expected(key,"DCP3"))

    def test_source_size_includes_both_noise_draws(self):
        gen = torch.Generator().manual_seed(r.SEED)
        indices = [r.calibration_rows(gen) for _ in range(8)]
        self.assertEqual(sum(map(len,indices)),832)
        for part in indices:
            self.assertEqual(len(part.unique()),104)
            self.assertTrue(torch.equal(part[part<1800]+1800,part[(part>=1800)&(part<3600)]))
            self.assertEqual(int((part>=3600).sum()),8)

    def test_stage_isolation(self):
        tasks = r.tasks("DCP1")
        done = set()
        for _ in tasks:
            done.update(t[0] for t in tasks if set(t[3])<=done)
        self.assertEqual(len(done),44)
        for name,job,(parent,stage,side,key),deps,files in tasks:
            self.assertEqual(parent,"DCP1")
            self.assertTrue(all(r.ROOT/side in file.parents for file in files))
            if stage=="score" and key!="pairs":
                self.assertEqual(modes(key),["raw","restored"])
                self.assertEqual(deps,[side+"-predict-"+str(a.KEYS.index(key)//3)])
        for key in a.KEYS:
            meta=dict(**r.signature("wisig",key,"DCP2"),parameters=r.expected(key,"DCP2"))
            r.validate("wisig",key,"DCP2",meta)
            for changed in (dict(side="lora"),dict(target_reads=1),dict(parent_key="DCP0"),
                            dict(parent="other"),dict(U_label_reads=1)):
                with self.assertRaises(ValueError):
                    r.validate("wisig",key,"DCP2",dict(meta,**changed))

    def test_width_and_cross_aperture_shapes(self):
        def signature(n):
            net = a.build("DCP8","DGD6",n)
            return [(k,p.shape) for k,p in net.named_parameters()]
        self.assertEqual(signature(256),signature(8192))
