import tempfile
from pathlib import Path
from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_innovation_tilt as t


class InnovationTest(TestCase):
    def test_energy_is_fixed_in_every_window(self):
        g=torch.Generator().manual_seed(19)
        for size in (256,8192):
            base=torch.randn(5,size,generator=g,dtype=torch.complex64)*.003
            other=torch.randn(5,size,generator=g,dtype=torch.complex64)
            other[0]=0.
            other[1]=-base[1]
            a,b,missing=t.orient(base,other)
            self.assertEqual(missing.tolist(),[True,False,False,False,False])
            for level in t.DIRECTIONS:
                x,y=t.tilt(a,b,level)
                torch.testing.assert_close(t.rms(t.u.window(x+y)),t.rms(a),atol=1e-7,rtol=1e-5)
                torch.testing.assert_close((x+y)[:2],base[:2])
                torch.testing.assert_close(t.rms(y[1:]),abs(level)*t.rms(x[1:]))

    def test_direct_donor_and_whole_arm_attribution(self):
        g=torch.Generator().manual_seed(37)
        panes=[]
        for _ in range(2):
            idx=torch.randint(2,(20,),generator=g)
            base=torch.rand(20,6,generator=g)>.5
            x=torch.rand(20,19,generator=g)>.5
            panes.append((base,idx,x,*[torch.ones_like(idx,dtype=torch.bool)]*3,torch.zeros_like(idx,dtype=torch.bool)))
        r=t.report(panes,'wisig')
        for j,k in enumerate(t.FORMS[1:5]):
            arm=r['drops'][k]
            z=r['variants'][k]
            self.assertEqual(sum(v['delta'] for v in arm['donor']),z['guard']['delta'])
            for b in range(2):
                self.assertEqual(arm['whole'][b]['delta'],z['count']-r['solo'][1-b])
                removed=0
                for _,idx,x,*_ in panes:
                    ctrl=torch.where(idx==b,x[:,7+j%2],x[:,0])
                    removed+=int(ctrl.sum())
                self.assertEqual(arm['matched'][b]['delta'],z['count']-removed)

    def test_reject_wrong_domain_before_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'runs'/t.PARENT
            (root/'wisig').mkdir(parents=True)
            (root/'CODE_COMMIT').write_text(t.COMMIT)
            torch.save(dict(side='lora',parent=t.n.PARENT,seed=t.n.SEED,n=1800),root/'wisig'/'nested.pt')
            with self.assertRaisesRegex(ValueError,'same-domain'):
                t.locked(Path(tmp),'wisig')
