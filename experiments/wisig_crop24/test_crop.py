import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'code'))
import numpy as np
from leo_practical.channel import Config,receiver_for_session,normalize_input
from leo_practical.residual import ResidualChannel as Original
from tail import ResidualChannel as Aligned
from run import SCENES,validate

def reject(call):
    try:call()
    except ValueError:return
    raise AssertionError('invalid input accepted')

x=normalize_input(np.exp(.097j*np.arange(256)))[0]
for scene in SCENES:
    cfg=Config(fs_hz=25e6,scenario=scene,processing_route='residual',mode='post_sync',
        equalization_enabled=False,input_processing_state='WiSig_equalized1_center256_unit_rms')
    rx=receiver_for_session(cfg,2027,'virtual_target_session0')
    src=Original(cfg,388,rx).process(x)[0]
    dst=Aligned(cfg,388,rx).process(x)[0]
    np.testing.assert_allclose(dst[:256],src,atol=1e-6)
    assert len(dst[24:])==256 and np.any(abs(dst[256:])>0)
reject(lambda:Aligned(cfg,388,rx).process(x[:-1]))
reject(lambda:validate(np.full((2,3,2),6,dtype=np.uint8),2))
reject(lambda:validate(np.zeros((2,2,2),dtype=np.uint8),2))
print('PASS: six original prefixes, new tails, negative length/class/seed')

