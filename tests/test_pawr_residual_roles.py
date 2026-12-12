from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import torch

from experiments.pamf_lora_main import pawr_split_residual_roles as m


class ResidualRolesTest(TestCase):
    def test_same_packet_reference_at_batch_limits(self):
        for n,length in ((3,256),(4,256),(48,256),(24,8192)):
            ref=torch.arange(1,n+1).float()[:,None].expand(n,length).to(torch.complex64)
            pair=torch.stack((ref,-ref),1)
            ix=torch.arange(n)%2
            data=dict(t=ref[:,None],pair=pair,menu=pair[:,:,None].expand(n,2,3,length))
            zero=m.window(ref)*0.
            predictions=zero[:,None,None].expand(n,2,2,*zero.shape[1:])
            with patch.object(m.z,'fields',return_value=(predictions,0)),patch.object(m,'phase_field',return_value=zero):
                waves,_,_=m.predict(data,ix,None,None,None,None)
            correct=m.u.at(pair,ix)
            for key in ('joint_d','joint_g','opposite_only','complement','plus_phase'):
                torch.testing.assert_close(waves[:,m.NAMES.index(key)],correct,atol=0,rtol=0)

    def test_matched_reference_and_peer_interventions(self):
        torch.manual_seed(73)
        axis,local,context,phase=torch.randn(4,6,8,32,dtype=torch.complex64)
        peer=m.peer_field(m.project(local,axis),m.project(context,axis))
        idx=torch.arange(len(axis))%2
        outputs,opposite,_,_,miss,_=m.render(axis,peer,m.project(phase,axis),idx)
        self.assertFalse(miss.any())
        torch.testing.assert_close(outputs[0],outputs[8]+outputs[9])
        for k in (0,1,2,3,4,6,7):
            torch.testing.assert_close(m.rms(outputs[k]),m.rms(axis))
        torch.testing.assert_close(opposite,torch.where(idx[:,None,None]==0,outputs[7],outputs[6]))
        swapped=m.render(axis,peer,m.project(phase,axis),1-idx)[0]
        torch.testing.assert_close(outputs[0],swapped[0])
        torch.testing.assert_close(outputs[6],swapped[7])

    def test_wrong_phase_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'runs'/m.PHASE
            (path/'lora').mkdir(parents=True)
            (path/'CODE_COMMIT').write_text(m.PHASE_COMMIT)
            torch.save(dict(side='wisig',seed=m.s.SEED,steps=m.s.STEPS,parent=m.z.PARENT,train=1800),path/'lora'/'fields.pt')
            with self.assertRaisesRegex(ValueError,'phase path'):
                m.load_phase(Path(tmp),'lora')
