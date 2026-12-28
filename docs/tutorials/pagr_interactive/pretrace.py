"""Record the frozen PGT2 front end using the tutorial's synthetic input only."""
from pathlib import Path
import json,sys,torch as t
sys.path.insert(0,str(Path(sys.argv[1])))
import recovery
from iq_inverse import delay,gradient,iq,power
from repeat_fusion import repeated_reference
t.set_num_threads(2)
def pair(z):return t.view_as_real(z[0].resolve_conj()).T.tolist()
@t.inference_mode()
def trace(side,m,P):
    base=recovery.load_recovery(side).core.base
    b=base.base
    z=t.complex(*t.tensor(m['waves'][0])).unsqueeze(0)
    scale=power(z).mean(1,True).clamp_min(1e-12).sqrt()
    y=z/scale
    d,e=b.gain(y,64),b.gain(y,256)
    f=y+.5*(d+e)
    a=b.fir(t.cat((iq(y),iq(f),iq(gradient(y))),1)).tanh()
    c=t.complex(a[:,::2],a[:,1::2])
    terms=.1*c*t.stack((delay(f,1),f,delay(f,-1)),1)
    u=f+terms.sum(1)
    ref,_=repeated_reference(y,P)
    s=base.repeat(y,u)
    print(side,type(base.repeat),getattr(base.repeat,'bounded',None))
    target=t.complex(*t.tensor(m['extra'][0])).unsqueeze(0)
    t.testing.assert_close(s*scale,target,rtol=1e-5,atol=2e-6)
    values=[z,d*scale,e*scale,f*scale,*[v*scale for v in terms.unbind(1)],u*scale,ref*scale,s*scale]
    print([round(v[0,42].real.item(),7) for v in values])
    return [pair(v) for v in values]
data=json.loads(Path('work/pg_ex.json').read_text(encoding='utf8'))
result=[trace(side,m,p) for m,side,p in zip(data,['wisig','lora'],[20,1024])]
Path('work/pretrace.json').write_text(json.dumps(result,allow_nan=False,separators=(',',':')),encoding='utf8')
