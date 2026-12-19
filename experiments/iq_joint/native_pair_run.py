"""Matched direct receiver restoration and aligned detail recovery on fixed paired draws."""
import sys
import time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import native_pair as m
import dynamic_replay_run as replay
import packet_diversity_run as fixed
import edit_risk_run as risk
from native_pair import ARMS,Recovery,choose,config,first,group,N,rms
from dynamic_replay_run import old,stored,branch
from margin_components_run import directional_cost,mixed_outputs,paired_wave,microbatches
from fingerprint_preserve import FrozenReadout,margin,SEQ,TF,PA,RESPONSE
import complex_wave_run as previous
from complex_wave_run import load_source,items,batches,normalized_target,energy,support
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from fit import export,policy
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate

RUN="20261219-phase1-iq-native-pair-wisig-lora-m96-r144"
SHARDS=8
EPOCHS=4
SEED=2026123801
REDRAW=2026123611
BATCH=74
STEPS=EPOCHS*SHARDS*75
FIELDS=("loss","received","restored","level","identity","joint","coverage","pair_wave","layers",
        "base_reward","local_reward","risk","evidence","native_size","detail_size",
        "raw_fix","native_fix","detail_fix","new_fix","grad")
evaluate=partial(risk.evaluate,selector=m.select,actions=N,absolute=True)
stats=partial(risk.stats,actions=N)


def metadata(side,key):
    base=replay.metadata(side,"DYN0")
    return dict(side=side,stage=key,origin=first(key),shared_prediction=first(key),
                seed=SEED,redraw=REDRAW,draw_seed=base["draw_seed"],reader_seed=base["reader_seed"],
                parent="PDV4",sources=base["sources"],packets=1200,bank=(b.RUNS/previous.RUN/side).as_posix(),
                epochs=EPOCHS,steps=STEPS,updates=STEPS if key==first(key) else 0,batch=BATCH,
                U_label_reads=0,target_reads=0,labelled_identity_updates=0,f_updated=False,
                paired=True,choices=N+1,**config(key))


def assemble(side,key):
    model=Recovery(key,b.N[side])
    model.parent=branch(side,fixed,"PDV0")
    model.parent.key="PDV4"
    return model


def relative_change(wave,start,goal):
    scale=rms(start)
    before=energy((start-goal)/scale)
    after=energy((wave-goal)/scale)
    return (after-before)/(before+.02)+3.*energy((wave-start)/scale)


def route_labels(prior,actions,teacher,reliability):
    confidence,label=teacher.softmax(1).max(1)
    initial=prior.argmax(1)==label
    match=actions.argmax(2)==label[:,None]
    hard=match.float()-initial[:,None].float()
    now=support(actions,label[:,None])
    soft=now-support(prior,label)[:,None]
    trust=confidence.square()*reliability*(.15+.85*reliability)
    weighted=.5*(soft+hard)*trust[:,None]
    return weighted,hard,soft,initial,match


def distribution_loss(logits,delta):
    prob=torch.stack((1.-delta.abs(),delta.relu(),(-delta).relu()),2)
    return -(prob*logits.log_softmax(2)).sum(2).mean()


def objective(side,key,net,reader,project,data,pairs):
    y,a,s,quiet,x,teacher,clean,prior,reference,center,reliability=data
    cfg=config(key)
    waves,simple,aux,p1,p2=net(y,a)
    native,detail=waves[:,1],waves[:,2]
    target=normalized_target(side,x,a)
    receive_loss=relative_change(native,y,s).mean()
    detail_loss=relative_change(detail,a,target).mean()
    # y-s and a-quiet isolate the effect of one precise noise realization
    # without removing the channel from the native-coordinate reference.
    def noise_level(obs,clean_path):
        return (replay.blocks(obs-clean_path)/(replay.blocks(clean_path)+1.e-6)).log1p().clamp_max(5.)
    actual=noise_level(y,s)
    propagated=noise_level(a,quiet)
    level=F.smooth_l1_loss(p1,actual)+F.smooth_l1_loss(p2,propagated)
    with torch.no_grad():
        values=reader(project(torch.cat((y,a,x))))
        raw,base,pristine=zip(*(t.chunk(3) for t in values),strict=True)
        raw_log=raw[0]
        label=teacher.argmax(1)
        trust=teacher.softmax(1).amax(1)*(.15+.85*reliability)
    with torch.set_grad_enabled(cfg['identity']):
        out=reader(project(torch.cat((native,detail))))
        left,right=zip(*(t.chunk(2) for t in out),strict=True)
        logits=torch.stack((left[0],right[0]),1)
        parent=torch.stack((raw_log,prior),1)
        updated=F.normalize(torch.stack((left[2][:,:,SEQ],right[2][:,:,SEQ]),1),dim=-1)
        source=torch.stack((F.normalize(raw[2][:,:,SEQ],dim=-1),reference),1)
        def distance(f):
            return (1.-(f*clean[:,None]).sum(-1)).mean(2)
        before=distance(source)
        seq=(distance(updated)-before)/(before.clamp_min(0.)+.03)
        gap=torch.stack((margin(raw_log,label),margin(prior,label)),1)
        now=torch.stack((margin(left[0],label),margin(right[0],label)),1)
        reward=(now-gap).tanh()*torch.exp(-gap.relu()/2.)
        harm=(gap>=0)*(-.01-now+gap).relu()/(1.+gap.abs())
        identity=(trust[:,None]*(.35*seq-.12*reward+.3*harm)).mean()
        joint=cover=layer=identity.new_zeros(())
        if cfg["direction"]:
            joint=.5*(directional_cost(logits[:,:1],raw_log,teacher,trust)
                      +directional_cost(logits[:,1:],prior,teacher,trust))
        if cfg["complement"]:
            # Guard the endpoint which still retains the reference. If both
            # disagree, optimize the better of the two new corrected waveforms.
            valid=(parent.argmax(2)==label[:,None])
            exclusive=valid&~valid.flip(1)
            protect=((gap.clamp(0.,2.)-now-.01).relu()*exclusive).sum(1)
            target_margin=margin(teacher,label).clamp(0.,2.)
            repair=(target_margin-now.amax(1)).relu()-(target_margin-gap.amax(1)).relu()
            cover=(trust*(protect+repair*(~valid.any(1)))).mean()
        if cfg["layers"]:
            layer=.5*(directional_cost(mixed_outputs(reader,raw,left),raw_log,teacher,trust)
                     +directional_cost(mixed_outputs(reader,base,right),prior,teacher,trust))
    paired=identity.new_zeros(())
    if cfg["paired_noise"]:
        sl=slice(0,2*pairs)
        paired=.5*(paired_wave((native-y)[sl],y[sl],s[sl],actual[sl])+
                   paired_wave((detail-a)[sl],a[sl],quiet[sl],propagated[sl]))
    with torch.no_grad():
        actions=torch.cat((raw_log[:,None],logits.detach()),1)
        gains,flips,movement,initial,hits=route_labels(prior,actions,teacher,reliability)
        # Auxiliary targets contain no transmitter ID. They are distances to
        # paired clean features and the change of clean-class soft support.
        def drift(feature):
            k=[SEQ,TF,PA,RESPONSE]
            return (1.-F.cosine_similarity(feature[:,:,k],pristine[2][:,:,k],dim=-1)).mean(1)
        measures=torch.stack([drift(t[2]) for t in (raw,left,right)],1)
        supervision=torch.cat((measures,movement[:,:,None]),2)
    basic=distribution_loss(simple,gains)
    local=distribution_loss(aux[:,:,:3],gains)
    risk_loss=distribution_loss(aux[:,:,3:6],flips)
    evidence=F.smooth_l1_loss(aux[:,:,6:],supervision,beta=.05)
    loss=(.5*(receive_loss+detail_loss)+.05*level+cfg["identity"]*identity+
          .22*joint+.12*cover+.2*paired+.22*layer+basic+local+.5*risk_loss+.3*evidence)
    stats=torch.stack((loss,receive_loss,detail_loss,level,identity,joint,cover,paired,layer,
                       basic,local,risk_loss,evidence,energy((native-y)/rms(y)).sqrt().mean(),
                       energy((detail-a)/rms(a)).sqrt().mean(),(hits[:,0]&~initial).float().mean(),
                       (hits[:,1]&~initial).float().mean(),(hits[:,2]&~initial).float().mean(),
                       (hits[:,1:].any(1)&~hits[:,0]&~initial).float().mean()))
    return loss,stats.detach()


def accumulate(side,key,net,reader,project,data):
    n=len(data[0])
    if n!=BATCH:
        raise ValueError("Expected a full paired batch")
    record=data[0].real.new_zeros(len(FIELDS)-1)
    for idx,pairs in microbatches(side,data[0].device):
        loss,stats0=objective(side,key,net,reader,project,[v[idx] for v in data],pairs)
        weight=len(idx)/n
        (loss*weight).backward()
        record+=weight*stats0
    return record


def smoke(side):
    key=ARMS[-8]
    model=assemble(side,key).eval().cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    with torch.no_grad():
        slot,single=next(batches(torch.Generator().manual_seed(SEED)))
        data=items(load_source(side,0),0,slot,single)
        y=data[0]
        torch.testing.assert_close(model.parent(y[:8]),data[1][:8],rtol=.001,atol=.001)
        outputs=model.proposals(y[:8])[1]
        assert torch.equal(outputs[:,0],y[:8]) and torch.equal(outputs[:,1],y[:8])
        torch.testing.assert_close(outputs[:,2],data[1][:8],rtol=.001,atol=.001)
        original=reader(project(data[1][:12]))
        torch.testing.assert_close(original[0],data[7][:12],rtol=.001,atol=.001)
        baseline=mixed_outputs(reader,original,original)
        torch.testing.assert_close(baseline,original[0][:,None].expand_as(baseline),rtol=.001,atol=.001)
    net=model.editor.train()
    values=accumulate(side,key,net,reader,project,data)
    norms=[float(torch.nn.utils.clip_grad_norm_(p.parameters(),1.,error_if_nonfinite=True))
           for p in (net.received.tap,net.received.mix,net.restored.tap,net.restored.mix,net.risk.simple,net.risk.head)]
    if min(norms)<=0 or not values.isfinite().all() or any(p.grad is not None for p in model.parent.parameters()):
        raise ValueError("Invalid training derivatives")
    torch.optim.AdamW(net.parameters(),lr=.0003).step()
    reader.close()
    with torch.inference_mode():
        model.eval()
        parts=model.proposals(y[:12])
        for k in group(key):
            model.key=k
            torch.testing.assert_close(model(y[:1]),choose(k,*parts)[0][:1],rtol=.001,atol=.001)
    # SincNet checks tensor versions when the reader first builds its filters.
    with torch.no_grad():
        results,_=evaluate(model,group(key),y[:12],ref,exact,side)
        dense,_=original_evaluate(model,group(key),y[:12],ref,exact,side,selector=choose)
        for actual,expected in zip(results,dense,strict=True):
            np.testing.assert_allclose(actual,expected,rtol=1.e-5,atol=1.e-5)
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,norms,torch.cuda.max_memory_allocated()//2**20,flush=True)


def fit(side,key):
    start=time.monotonic()
    torch.manual_seed(SEED)
    model=assemble(side,key)
    net=model.editor.train().cuda()
    ref,_,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    bank=[load_source(side,i) for i in range(SHARDS)]
    ids=torch.cat([q['ids'] for q in bank])
    scenes=torch.bincount(ids[:,3]).tolist()
    if (len(ids)!=21600 or ids[:,0].unique().numel()!=1200 or ids[:,0].min()<b.ROLES[side][0]
            or torch.bincount(ids[:,1]).tolist()!=[4320]*5 or scenes!=[2400,2400,4800,2400,2400,7200]):
        raise ValueError("Incomplete source coverage")
    opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    gen=torch.Generator().manual_seed(SEED)
    steps=0
    history=[]
    core=[p for k,p in net.named_parameters() if not k.startswith("risk.")]
    controls=list(net.risk.parameters())
    for epoch in range(EPOCHS):
        total=torch.zeros(len(FIELDS),device="cuda")
        for j in torch.randperm(SHARDS,generator=gen).tolist():
            for slot,single in batches(gen):
                data=items(bank[j],epoch,slot,single)
                opt.zero_grad(set_to_none=True)
                values=accumulate(side,key,net,reader,project,data)
                norm=torch.nn.utils.clip_grad_norm_(core,1.,error_if_nonfinite=True)
                torch.nn.utils.clip_grad_norm_(controls,1.,error_if_nonfinite=True)
                if not values.isfinite().all():
                    raise FloatingPointError("Invalid continuous correction loss")
                opt.step()
                sched.step()
                steps+=1
                total+=torch.cat((values,norm.reshape(1)))
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,key,steps,values.tolist(),round(time.monotonic()-start,2),flush=True)
        history.append((total/(SHARDS*75)).tolist())
    reader.close()
    guard.end_reader(ref)
    if steps!=STEPS:
        raise ValueError("Incomplete training")
    seconds=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    net.cpu().eval()
    counts=dict(U=dict(packets=1200,unique=43200*EPOCHS,noise_pairs=21600*EPOCHS,
                       clean=1200*EPOCHS,corrupt=43200*EPOCHS,scenes=[2*i for i in scenes]),
                receiver_slots=torch.bincount(ids[:,1]).tolist(),sequence_targets=EPOCHS)
    for k in group(key):
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=history,fields=FIELDS,
               params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in net.parameters()),
               seconds=seconds,peak_MiB=peak))
        print("FROZEN",side,k,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid dataset")
    if stage=="smoke":
        return smoke(side)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if key!=first(key):
        raise ValueError("Group leader only")
    if stage=="train":
        return fit(side,key)
    if stage=="predict":
        return predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery,
                  evaluator=evaluate,summarize=stats,
                  held_evaluator=partial(held_group,selector=choose,anchor_name="PDV4"))
    raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
