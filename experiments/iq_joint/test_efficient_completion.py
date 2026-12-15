import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import torch
from medium import SixScenes
from efficient_completion_run import recover,run


class ResumeTests(unittest.TestCase):
    def test_resume_exact_trajectory(self):
        def make():
            net=torch.nn.Linear(2,1)
            opt=torch.optim.AdamW(net.parameters(),lr=.000065)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,6268,eta_min=3e-6)
            sampler=SixScenes(np.arange(240)^1,60,"wisig",True,extra=1)
            return net,opt,sched,sampler
        m,o,s,a=make()
        for _ in range(4000):
            a.plan(48)
            o.zero_grad()
            m(torch.ones(2)).sum().backward()
            o.step()
            s.step()
        with tempfile.TemporaryDirectory() as tmp,patch.object(torch.cuda,"set_rng_state"):
            path=Path(tmp)/"snapshot.pt"
            torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),schedule=s.state_dict(),
                side="wisig",arm="Q0",seed=2,step=4000,source="s",parent="p",
                exposure=288000,accepted=123,cuda_rng=torch.zeros(1)),path)
            m2,o2,s2,a2=make()
            with self.assertRaises(ValueError):
                recover(path,m2,o2,s2,a2,"wisig","Q0",9,6268,"s","p",48)
            self.assertEqual(recover(path,m2,o2,s2,a2,"wisig","Q0",2,6268,"s","p",48),
                             (4000,123,288000))
            for _ in range(4):
                for one,two in zip(a.plan(48),a2.plan(48)):
                    np.testing.assert_array_equal(one,two)
                for net,opt,sched in [(m,o,s),(m2,o2,s2)]:
                    opt.zero_grad()
                    net(torch.ones(2)).sum().backward()
                    opt.step()
                    sched.step()
                torch.testing.assert_close(m.weight,m2.weight,atol=0,rtol=0)
                self.assertEqual(s.get_last_lr(),s2.get_last_lr())

    def test_reject_retraining_and_rescoring(self):
        with self.assertRaises(ValueError):
            run("train","lora","Q6")
        with self.assertRaises(ValueError):
            run("predict","lora","Q0")
