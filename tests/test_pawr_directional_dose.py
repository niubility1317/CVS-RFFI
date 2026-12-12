import tempfile
from pathlib import Path
from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_directional_dose as d


class DirectionalDoseTest(TestCase):
    def test_signed_table_and_equal_energy(self):
        torch.manual_seed(6)
        for n in (256,8192):
            ref=torch.randn(4,n,dtype=torch.complex64)
            axis=d.window(ref*.003)
            u,v=torch.randn(2,*axis.shape,dtype=torch.complex64)*.1
            positive=d.table(ref,axis,u,v).unflatten(1,(3,6))
            negative=d.table(ref,axis,u,-v).unflatten(1,(3,6))
            torch.testing.assert_close(positive,negative[:,:,[0,1,3,2,5,4]])
            for i,scale in enumerate(d.DOSES):
                for j in range(6):
                    wave=d.window(positive[:,i,j]-ref)
                    torch.testing.assert_close(d.rms(wave),scale*d.rms(axis),rtol=1e-5,atol=1e-6)

    def test_joint_marginal_rejects_a_harmful_direction(self):
        # Both other-only actions improve, but the positive joint falls below its single-component counterpart.
        q=torch.zeros(18)
        q[:6]=torch.tensor([0.,.12,.32,.05,.23,.21])
        models=[(torch.zeros(2),torch.ones(2),torch.zeros(2,18),q)]*4
        pred=d.select(torch.zeros(6,2),models)
        self.assertEqual(pred[0].tolist(),[0,2,4,5,5])

    def test_intervention_mappings(self):
        rng=torch.Generator().manual_seed(33)
        idx=torch.randint(2,(25,),generator=rng)
        hit=torch.rand(25,18,generator=rng)>.45
        ctl=torch.rand(25,5,generator=rng)>.5
        choices=torch.zeros(25,5,dtype=torch.long)
        slots=torch.arange(25)%6
        choice=6*(slots//2)+4+slots%2
        choices[:,3]=choice
        active=torch.ones(25,dtype=torch.bool)
        extra=torch.rand(25,6,generator=rng)>.45
        view=d.report([(ctl,idx,hit,choices,active,active,extra,~active)],"wisig")
        actual=hit[torch.arange(25),choice].int()
        self.assertEqual(view["only_other"]["delta"],int((actual-hit[torch.arange(25),choice-2].int()).sum()))
        self.assertEqual(view["only_self"]["delta"],sum(x["delta"] for x in view["supplemental"]))
        self.assertEqual(view["whole"][0]["delta"],int(actual.sum()-extra[:,5].sum()))

    def test_reject_inconsistent_source(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"runs"/d.PARENT
            (path/"wisig").mkdir(parents=True)
            (path/"CODE_COMMIT").write_text(d.COMMIT)
            torch.save(dict(side="lora",parent=d.z.PARENT,train=1800,steps=d.z.STEPS,seed=d.z.SEED),path/"wisig/updates.pt")
            with self.assertRaisesRegex(ValueError,"tangent fit source"):
                d.frozen(Path(root),"wisig")
