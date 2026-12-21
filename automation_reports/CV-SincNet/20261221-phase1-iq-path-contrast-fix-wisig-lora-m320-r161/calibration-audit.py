"""Post-fit conditional calibration audit on natural and held source IQ only."""
import sys,json
import torch
import path_contrast_run as r
import path_contrast as m
from fit import policy,load
from fingerprint_preserve import margin
b=r.b


@torch.no_grad()
def probe(side,g):
    if side=='wisig':
        import rx_run
        rx_run.bind()
    lead=m.ARMS[g*20]
    path=b.RUNS/r.RUN/side/lead
    actual=b.read(path/'frozen.json')
    assert all(actual[k]==v for k,v in r.metadata(side,lead).items())
    model=load(path/'final.pt',m.Recovery(lead,b.N[side])).cuda().eval().requires_grad_(False)
    ref,_,project=b.get_reader(side)
    guard=r.FrozenStudy('FG04')
    guard.begin_reader(ref)
    reader=r.FrozenReadout(side,ref)
    ids=r.ids_for(side)
    all_results=[]
    def measure(features,hit):
        packed=[]
        for head in model.heads[m.FIT:]:
            score,_,signal=head(features)
            coeff=head.calibration
            flip,pos=(((signal-coeff[0])/coeff[1])*coeff[2]+coeff[3]).sigmoid().unbind(2)
            zero=torch.zeros_like(flip[:,:1])
            pfix=torch.cat((zero,flip*pos),1)
            pharm=torch.cat((zero,flip*(1.-pos)),1)
            packed.append(torch.stack((score,pfix,pharm),1))
        return torch.cat((hit[:,None].float(),torch.cat(packed,1)),1).cpu()

    def summarize(parts,label):
        data=torch.cat(parts)
        hit=data[:,0].bool()
        gain=(hit.float()-hit[:,:1].float()).double()
        for i,head in enumerate(model.heads[m.FIT:]):
            score,pfix,pharm=data[:,1+3*i:4+3*i].unbind(1)
            predicted=(pfix-pharm).double()
            chosen=score.argmax(1)
            flags=torch.nn.functional.one_hot(chosen,9).double()
            for action in range(10):
                if action==0:
                    mask=flags
                    name="selected"
                elif action==1:
                    # Keep observed action frequencies fixed while removing all packet dependence.
                    mask=flags.mean(0,keepdim=True).expand_as(flags)
                    name="independent"
                else:
                    mask=torch.zeros_like(flags)
                    mask[:,action-1]=1.
                    name="path"+str(action)
                row=dict(side=side,key=m.group(lead)[i+m.FIT],code="LMNOPQRST"[i],group=g,
                         partition=label,kind=name,n=len(hit),changed=int((chosen!=0).sum()),
                         actual_fix=float((mask*gain.relu()).sum()),actual_harm=float((mask*(-gain).relu()).sum()),
                         predicted_fix=float((mask*pfix).sum()),predicted_harm=float((mask*pharm).sum()),
                         actual=float((mask*gain).sum()),predicted=float((mask*predicted).sum()))
                all_results.append(row)
    cal=r.calibration_table(side,model,reader,project)
    summarize([measure(tuple(t.cuda() for t in row[:3]),row[3].cuda()) for row in
               zip(*(t.split(96) for t in cal),strict=True)],"calibration")
    for label,train,fresh in [('held_cached',False,False),('held_new',False,True)]:
        grouped=[]
        all_ids=[]
        for j in (range(1,8,2) if train else range(8)):
            q=r.cache(side,j,ids[j])[4 if train else 5]
            pos=q['ids'][::18,0]
            assert len(pos)==(150 if train else 75)
            all_ids.append(pos)
            x=q['x'].cuda()
            cl=r.prior.readout(reader,project,side,x)[0]
            trust,lab=cl.softmax(1).max(1)
            scenes=q['ids'][:,3].view(-1,18)
            for scene in range(6):
                slots=(scenes==scene).long().argmax(1)+torch.arange(len(pos))*18
                assert torch.equal(pos,q['ids'][slots,0]) and (q['ids'][slots,3]==scene).all()
                y,a=[t[:,slots].cuda() for t in q['raw'][0]]
                if fresh:
                    noiseless=q['s'][slots].cuda()
                    sigma=(y-noiseless[None]).abs().square().mean((0,2)).sqrt()
                    rng=torch.Generator(device='cuda').manual_seed(2026125153+100*int(train)+j*8+scene)
                    y=noiseless[None]+sigma[None,:,None]*torch.randn(y.shape,dtype=y.dtype,device=y.device,generator=rng)
                    a=torch.cat([model.parent(p) for p in y.flatten(0,1).split(36)]).view_as(y)
                paired=[]
                for obs,base in zip(y,a,strict=True):
                    waves,features=model.observe(obs,base)
                    z=r.prior.readout(reader,project,side,waves.flatten(0,1))[0]
                    labels=lab.repeat_interleave(m.ACTIONS)
                    hit=(z.argmax(1)==labels).view(len(obs),m.ACTIONS)
                    grouped.append(measure(features,hit))
        assert torch.cat(all_ids).unique().numel()==600
        summarize(grouped,label)
    reader.close()
    guard.end_reader(ref)
    print(json.dumps(all_results,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
