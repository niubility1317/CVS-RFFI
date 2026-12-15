from unittest import TestCase
from unittest.mock import patch
import numpy as np
import physical_traces as p


class TraceTests(TestCase):
    def test_window_and_post_agc(self):
        u=np.ones(152,complex)
        state=np.zeros(len(u),int)
        state[-32:]=2
        h=np.column_stack([u,1j*u,2*u])
        t=dict(operator_main=1j*u,operator_image=.01*u,path_gain=abs(u),coefficients=h,
               state=state,pre_agc_signal=u,pre_agc_noise=.5*u)
        t["pre_agc_signal"][:24]=30
        m=dict(delays_samples_by_state=[[0,1,2],[0,3,4],[0,5,6]],
               agc_gain_db=20,output_frequency_hz=50,fs_hz=1e6)
        f=p.summarize(slice(24,152),m,t)
        np.testing.assert_allclose(f[0],[0,-10,0,10,0,20,0,1,2,0,.01,100,25,5e-5,20,0])
        np.testing.assert_allclose(f[1,[7,8,15]],[3,4,.5])

    def test_reject_incorrect_training_slot(self):
        with patch.multiple(p,create=True,side="wisig",packets=[None],groups=[0],
                            mates=[1],levels=[1],base=np.zeros((1,5,256))), \
             patch.object(p.pairs,"render",return_value=(np.ones(256),np.zeros(256),None,None,None)):
            with self.assertRaisesRegex(ValueError,"Trace does not correspond"):
                p.trace_one(0,0,0)
