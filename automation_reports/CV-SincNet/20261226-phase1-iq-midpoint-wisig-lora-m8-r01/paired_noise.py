"""CPU-only source diagnostics on the four training receivers. No query or TX truth."""
import os,sys,json
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['REC_FRAME_STUDY']='JSP'
import torch
from frame_guard_run import b,bank,split,assignment,signature
from band_repair import rms,align
from ramp_field import reference_rotation
import midpoint_edit as q


@torch.no_grad()
def measure(side):
    if side=='wisig':
        import rx_run
        rx_run.bind()
    ids,groups=assignment(side)
    held=signature(side,'JSP3')['held_rx']
    root=b.RUNS/'20261226-phase1-iq-midpoint-wisig-lora-m8-r01'/side
    rows=[]
    for j in range(16):
        item=bank.source(side,j,ids)
        train,_=split(item,groups,held)
        keys=q.indices(train)
        mask,mid=torch.load(str(root/f'midpoint{j}.pt'),map_location='cpu',weights_only=True,mmap=True)
        assert torch.equal(mask,keys)
        data=item['data']
        clean=item['clean'][train].argmax(1)
        for i,v in enumerate(b.VIEWS[1:]):
            index=keys[i::6]
            x=data['y'][3600+train]
            ref=x/rms(x)
            def residual(w):
                t=w/rms(w)
                return align(t*reference_rotation(ref,t).conj(),ref)-ref
            a,beta=[residual(data['final'][ix]) for ix in (index,index+1800)]
            c=residual(mid[i::6])
            va,vb=[data['teacher_scores'][ix].argmax(1) for ix in (index,index+1800)]
            err1,err2=va!=clean,vb!=clean
            mse=(a.abs().square()+beta.abs().square()).mean(1)*.5
            var=(a-beta).abs().square().mean(1)*.5
            bias=(a*beta.conj()).real.mean(1)
            torch.testing.assert_close(var+bias,mse,atol=1.e-6,rtol=1.e-5)
            center=c.abs().square().mean(1)
            naive=((a+beta)*.5).abs().square().mean(1)
            extrap=(2*c-(a+beta)*.5).abs().square().mean(1)
            items=torch.stack((mse,var,bias,center,naive,extrap,err1.float()+err2.float(),
                              (err1^err2).float(),(err1&err2).float(),(err1&err2&(va==vb)).float()),1)
            assert len(items)==240 and torch.isfinite(items).all()
            rows.append([v,len(items),*items.double().sum(0).tolist()])
    return rows


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(measure(sys.argv[1])))
