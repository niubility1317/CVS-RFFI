"""Frozen actions, paired noise and counterfactual source interventions. No target access."""
import sys,json
import numpy as np
import torch
from fit import load,policy
import balanced_modes_run as r
import window_action_run as legacy
import balanced_modes as m
from detail_residual import rms
from fingerprint_preserve import RESPONSE
b=r.b


@torch.no_grad()
def probe(side,index):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    key=m.ARMS[index*20]
    p=b.RUNS/r.RUN/side/key
    meta=b.read(p/"frozen.json")
    assert all(meta[k]==v for k,v in r.metadata(side,key).items())
    model=load(p/"final.pt",m.Recovery(key,b.N[side])).eval().requires_grad_(False).cuda()
    ids=b.held_ids(side)
    assert len(ids)==len(np.unique(ids))==300
    clean=b.tensor(b.roles(side,"U_s")[0][ids])
    clean=clean/rms(clean)
    ref,exact,_=b.get_reader(side)
    guard=r.FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=r.FrozenReadout(side,ref)
    rows=[]
    def read(wave):
        v=exact(wave)
        logits,joint,features,*_=reader(v)
        peak=r.old.spectrum(side,reader.r.response,v).argmax(-1)
        return logits.argmax(1),peak,joint,features[:,:,RESPONSE],v,features[:,:,r.prior.BRANCHES].mean(1)
    def read_multi(wave,label):
        obs=[]
        for batch in wave.flatten(0,1).split(64 if side=='lora' else 256):
            obs.append(b.forward(ref,exact(batch),side)[0].argmax(1))
        return torch.cat(obs).view(len(wave),-1)==label[:,None]
    for scene,view in enumerate(b.VIEWS[1:]):
        data=np.load(b.source_parent(side)/"R0"/(view+".npy"),mmap_mode='r',allow_pickle=False)
        assert data.shape==(300,2 if side=='wisig' else 4,b.N[side])
        rng=torch.Generator(device='cuda').manual_seed(2026124391+scene)
        measures=[]
        for j in range(0,300,24):
            sl=slice(j,j+24)
            y,s=b.tensor(data[sl,0]),b.tensor(data[sl,1])
            twin=s+rms(y-s)*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
            x=clean[sl]
            label=read(x)[0]
            quiet=model.parent(s)
            paths=[]
            for sample in (y,twin):
                a=model.parent(sample)
                d,features=model.inputs(sample,a)
                goal,split,teacher,weight=legacy.targets(side,(sample,a,s,quiet,x),d)
                heads=[head.details(a,d,features) for head in model.heads]
                paths.append((a,d,goal,teacher,heads))
            draws=[]
            for draw,(a,d,goal,teacher,heads) in enumerate(paths):
                initial,prior_peak,_,_,_,base_features=read(a)
                base=initial==label
                scale=rms(a)
                target=m.gain_edit(a,d,teacher)
                other=paths[1-draw]
                exact_delta=teacher-other[3]
                each=[]
                for i,(change,w,extra,coeff,physical) in enumerate(heads):
                    chosen,peaks,joint,response,v,candidate=read(a+change)
                    hit=chosen==label
                    moved=(prior_peak!=peaks).any(1)
                    alternate=legacy.reference_at(reader,side,v,prior_peak)
                    reset=reader.r.classify_features(joint+(alternate-response).mean(1)).argmax(1)==label
                    partner=other[4][i][1]
                    temporal=m.gain_edit(a,d,w.mean(2,True).expand_as(w))+extra
                    swapped=m.gain_edit(a,d,partner)+extra
                    direct=target+extra
                    common=m.gain_edit(a,d,.5*(w+partner))+extra
                    tweaks=[a+temporal,a+swapped,a+direct,a+m.gain_edit(a,d,w),a+common]
                    if m.config(m.group(key)[i])['physical']!='none':
                        tweaks.append(a+(change-physical))
                    controls=read_multi(torch.stack(tweaks,1),label)
                    flat,swap,ideal,none,pooled=controls[:,:5].unbind(1)
                    no_mode=controls[:,5] if controls.size(1)>5 else hit
                    reverted=joint[:,None]+(base_features-candidate)
                    pred=reader.r.classify_features(reverted.flatten(0,1)).argmax(1).view(len(a),4)
                    restored=pred==label[:,None]
                    def mean(t):
                        return t.flatten(1).mean(1)
                    def norm(t):
                        return ((t/scale).abs().square().mean(1)).sqrt()
                    def sq(t):
                        return ((t/scale).abs().square().mean(1))
                    fix,loss=~base&hit,base&~hit
                    fields=dict(prior=base,restored=hit,fix=fix,harm=loss,moved=moved,
                            fix_moved=fix&moved,harm_moved=loss&moved,peak_won=~hit&reset,peak_lost=hit&~reset,
                            flat_won=~hit&flat,flat_lost=hit&~flat,swap_won=~hit&swap,swap_lost=hit&~swap,
                            ideal_won=~hit&ideal,ideal_lost=hit&~ideal,off_won=~hit&none,off_lost=hit&~none,
                            freq=w[:,0].mean(1),time=w[:,1].mean(1),variation=w.std(2).mean(1),
                            action_error=mean((w-teacher).square()),half_error=mean((.5-teacher).square()),
                            delta_error=mean((w-partner-exact_delta).square()),zero_error=mean(exact_delta.square()),
                            change=norm(change),novel=norm(extra),swap_change=norm(swapped-change),
                            flat_change=norm(temporal-change),wave_error=sq(a+change-goal),
                            prior_error=sq(a-goal),teacher_error=sq(a+direct-goal))
                    fields.update(physical_won=~hit&no_mode,physical_lost=hit&~no_mode,mode_rms=norm(physical),
                                  mode_abs=coeff.abs().mean(1),mean_won=~hit&pooled,mean_lost=hit&~pooled)
                    for col,name in enumerate(('seq','tf','pa','response')):
                        fields[name+'_won']=~hit&restored[:,col]
                        fields[name+'_lost']=hit&~restored[:,col]
                    each.append(torch.stack(tuple(fields.values()),1))
                draws.append(torch.stack(each,1))
            measures.append(torch.stack(draws).cpu())
        values=torch.cat(measures,1)
        assert values.shape==(2,300,20,len(fields)) and values.isfinite().all()
        for draw,v in zip(("original","redraw"),values,strict=True):
            for i,k in enumerate(m.group(key)):
                row=dict(side=side,key=k,scene=view,draw=draw,n=len(v))
                row.update({name:float(x) for name,x in zip(fields,v[:,i].double().sum(0),strict=True)})
                assert row['prior']+row['fix']-row['harm']==row['restored']
                rows.append(row)
    reader.close()
    guard.end_reader(ref)
    print(json.dumps(rows,allow_nan=False))


if __name__=="__main__":
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
