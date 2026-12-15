import unittest
import torch
import numpy as np
from medium import ARMS, SixScenes, STEPS, model, loss
from many import Many
from panel import SCREEN_ARMS
from predict import modes


class MediumTests(unittest.TestCase):
    def test_representative_schedule(self):
        # Exhaust all possible initial clean phases in a complete four-visit window.
        for start in range(10):
            sampler = SixScenes(np.arange(8)^1,2,"lora",True,extra=1)
            sampler.phase.fill(start)
            all_scenes = [set() for _ in range(8)]
            for _ in range(4):
                ids,slots,masked = sampler.plan(8)
                for i,idx in enumerate(ids):
                    all_scenes[idx].update((kind,int(slots[i,kind]%3)) for kind in (0,1)
                                           if not masked[i,kind])
            self.assertTrue(all(len(seen)==6 for seen in all_scenes))
            sampler.validate_coverage(sampler.coverage())
            sampler.counts[0,0]=2
            with self.assertRaises(RuntimeError):
                sampler.validate_coverage(sampler.coverage())

    def test_shapes_assignment_and_gradient(self):
        torch.set_num_threads(2)
        class Reader(torch.nn.Module):
            def forward(self,x):
                h = x[:,:16].flatten(1)
                return h[:,:10],h
        self.assertEqual(STEPS,{"wisig":6268,"lora":16600})
        for key in ARMS:
            self.assertIn(key,SCREEN_ARMS)
            self.assertEqual(modes(key),["raw","restored"])
        for key,old in [("U1","N4"),("U2","N5")]:
            model(key).load_state_dict(Many(old).state_dict(),strict=True)
        for n in (256,8192):
            x = torch.randn(4,n,dtype=torch.complex64)
            y = x+.08*torch.randn_like(x)
            m = model("U4")
            value,_ = loss(m,"U4",Reader(),torch.view_as_real,x,y,x,
                           torch.tensor([0,0,1,1]),"lora")
            value.backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))
            with torch.no_grad():
                torch.testing.assert_close(m(y[:1]),m(y)[:1],atol=2e-5,rtol=1e-4)
