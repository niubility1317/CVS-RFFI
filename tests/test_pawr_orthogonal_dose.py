from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from experiments.pamf_lora_main import pawr_split_orthogonal_dose as o


class PhaseDoseTests(TestCase):
    def setUp(self):
        torch.manual_seed(2183)
        torch.set_num_threads(2)

    def test_actual_2183_response_and_phase_radial_partition(self):
        for n in (256,8192):
            states=torch.randn(4,5,n,dtype=torch.complex64)
            ref=states[:,4]
            axis=.003*o.d.window(ref)
            x,_,features=o.m.describe(states,ref)
            operators=[[o.d.c.Estimator(v.size(-1),7).eval() for _ in range(2)] for v in features]
            for ops in operators:
                for net in ops:
                    torch.nn.init.normal_(net.predict[-1].weight,std=.003)
            p=o.d.s.Field(24,2,True).eval()
            atoms,_,base=o.PhaseEnvelope.features(states,ref,axis,None,None,(operators,p))
            self.assertLess((atoms[:,:,1]*atoms[:,:,2].conj()).real.abs().max(),1e-5)
            torch.testing.assert_close(o.PhaseEnvelope.original(axis,base,None),
                o.m.direct_step(axis,o.m.fields(states,ref,operators)[:,0])[0])
            no_d=states.clone()
            no_d[:,1:3]*=1.4j
            after,_,_=o.PhaseEnvelope.features(no_d,ref,axis,None,None,(operators,p))
            torch.testing.assert_close(after[:,:,[0,2,3]],atoms[:,:,[0,2,3]])

    def test_wrong_side_is_rejected_before_loading_any_network(self):
        with TemporaryDirectory() as tmp:
            parent=Path(tmp)/"runs"/o.PARENT
            (parent/"lora").mkdir(parents=True)
            (parent/"CODE_COMMIT").write_text(o.COMMIT)
            torch.save(dict(side="wisig",parent=o.m.PARENT,seed=o.m.SEED,steps=o.m.STEPS,train=1800),
                       parent/"lora"/"fields.pt")
            with self.assertRaisesRegex(ValueError,"domain"):
                o.PhaseEnvelope.load(Path(tmp),"lora")
