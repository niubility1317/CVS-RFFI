"""Same source packets and updates. Change independent draws, scene quota or dose only."""
from multiprocessing import get_context
import sys
import numpy as np
import torch

import bindings as b
import local_step_run as parent
from fit import policy
from frozen_guide_run import FrozenStudy
from panel import STEP_REPLAY_ARMS as ARMS
from action_surface_run import SHARDS,coverage

RUN="20261217-phase1-iq-matched-replay-wisig-lora-m28-r82"
SIMULATION=2026122501


def design(key):
    if key not in ARMS:
        raise ValueError("Unknown replay schedule")
    i=ARMS.index(key)+2
    return bool(i&8),bool(i&4),bool(i&2),bool(i&1)


def first(key):
    design(key)
    return ARMS[ARMS.index(key)&~1]


def group(key):
    j=ARMS.index(first(key))
    return ARMS[j:j+2]


def rule(key):
    return "LSA15" if design(key)[3] else "LSA14"


def metadata(side,key):
    uniform,repeat,dose,_=design(key)
    same=first(key)==key
    return dict(parent.metadata(side,rule(key)),stage=key,origin=first(key),shared_prediction=first(key),
                reused=not same,updates=parent.UPDATES if same else 0,
                uniform=uniform,repeat=repeat,dose=dose,extra_seed=SIMULATION,
                supplemental=(b.RUNS/RUN/side).as_posix())


def previous(side,index):
    d=torch.load(b.RUNS/parent.RUN/side/f"shard{index}.pt",map_location="cpu",weights_only=True)
    if d["meta"]!=parent.metadata(side,"LSA0") or d["index"]!=index:
        raise ValueError("Wrong original receiver or source shard")
    return d["data"]


def render(side,ids):
    # The simulator modules are deliberately imported only inside a fresh child.
    import pairs
    if side=="wisig":
        import rx_run
        rx_run.bind()
    xl,rl,_=b.roles(side,"L_s")
    xu,ru,_=b.roles(side,"U_s")
    keep=np.setdiff1d(np.arange(len(xu)),b.held_ids(side))
    packets=np.concatenate([xl,xu[keep]])
    groups=np.concatenate([rl,ru[keep]])
    pairs.api=b.sim_imports()
    out=np.empty((len(ids),6,2,b.N[side]),np.complex64)
    for i,j in enumerate(ids):
        for sc,view in enumerate(b.VIEWS[1:]):
            key=f"balanced-{SIMULATION}-{j}-{sc}"
            out[i,sc]=pairs.render(side,packets[j],key,groups[j],view)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite independent redraw")
    return out


def positions(info):
    ids,_,code,scene=info.unbind(1)
    unique,rank=torch.unique(ids,sorted=True,return_inverse=True)
    if len(unique)!=200 or len((rank*25+code).unique())!=5000:
        raise ValueError("Unmatched original calibration examples")
    pos=torch.empty(200,25,dtype=torch.long)
    pos[rank,code]=torch.arange(len(info))
    if not all(torch.equal(scene[pos[:,k:k+6]].sort(1).values,torch.arange(6).expand(200,-1))
               for k in (0,6,18)):
        raise ValueError("Failed baseline scene quotas")
    if not torch.equal(scene[pos[:,12:18]],torch.tensor([2,2,5,5,5,5]).expand(200,-1)):
        raise ValueError("Failed baseline hard-scene quota")
    return unique,pos


@torch.no_grad()
def prepare(side,index,smoke=False):
    info=previous(side,index)[-1]
    ids,pos=positions(info)
    src=b.source_parent(side)
    bank=parent.training_bank(side,src)
    extra=parent.extra_bank(side,len(bank))
    mates=np.load(src/"mate.npy",allow_pickle=False)
    groups,levels=parent.load_order(side,src,mates,b.ROLES[side][0])
    expected=parent.fresh(groups,mates,b.ROLES[side][0])[index].reshape(-1)
    if ids.tolist()!=sorted(expected.tolist()):
        raise ValueError("Unexpected physical IDs")
    if smoke:
        ids=ids[:10]
    with get_context("spawn").Pool(1) as pool:
        new=pool.apply(render,(side,ids.tolist()))
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    pool=parent.load_pool(side).cuda()
    saved=[]
    chunk=10 if side=="lora" else 40
    for start in range(0,len(ids),chunk):
        rows=np.asarray(ids[start:start+chunk].tolist(),dtype=np.int64)
        x=b.tensor(bank[rows,0])
        teacher=b.forward(ref,exact(x),side)[0]
        for i in range(12):
            sc=i%6
            if i<6:
                data=new[start:start+chunk,sc]
                y,s=b.tensor(data[:,0]),b.tensor(data[:,1])
            else:
                slot,kind=divmod(i,2)
                data=extra[rows,slot-1,kind]
                y,s=b.tensor(data[:,0]),b.tensor(data[:,1])
                scenes=info[pos[start:start+len(rows),i],3]
                if scenes.tolist()!=((levels[rows]+slot)%3+kind*3).tolist():
                    raise ValueError("Mismatched noise dosage")
                # Each packet gets three no-added-noise and three half-noise conditions.
                half=(torch.arange(start,start+len(rows))+scenes)%2
                y=s+.5*half[:,None].cuda()*(y-s)
            result=parent.records(ref,exact,project,side,y,x,s,teacher,pool)
            if smoke:
                parent.check_real(side,pool,ref,exact,y,result)
                guard.end_reader(ref)
                print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
                return
            saved.append([t.cpu() for t in result[:3]])
        print("EXPOSURES",side,index,start+chunk,flush=True)
    guard.end_reader(ref)
    data=[torch.stack(v).reshape(-1,12,chunk,*v[0].shape[1:]).transpose(1,2).flatten(0,1).contiguous()
          for v in zip(*saved,strict=True)]
    if any(t.shape[:2]!=(200,12) for t in data):
        raise ValueError("Incomplete matched controls")
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(side=side,index=index,info=info,data=data,seed=SIMULATION),f)


def adjust(key,data,extra):
    uniform,repeat,dose,_=design(key)
    info=data[-1]
    ids,pos=positions(info)
    replace=pos[:,12:18]
    wanted=torch.arange(6).expand(len(ids),-1) if uniform else info[replace,3]
    original=pos[:,:6]
    same=original.gather(1,info[original,3].argsort(1)).gather(1,wanted)
    if not torch.equal(info[same,3],wanted) or not torch.equal(info[same,0],info[replace,0]):
        raise ValueError("Replay changed the intended clean packet or scene")
    for a,e in zip(data[:-1],extra,strict=True):
        if dose:
            a[pos[:,6:12]]=e[:,6:12]
        if repeat:
            a[replace]=a[same]
        elif uniform:
            a[replace]=e[:,:6]
    info[replace.flatten(),3]=wanted.flatten()


def bank(side,key):
    uniform,repeat,dose,_=design(key)
    parts=[]
    for i in range(SHARDS):
        v=previous(side,i)
        q=torch.load(b.RUNS/RUN/side/f"shard{i}.pt",map_location="cpu",weights_only=True)
        if (q["side"]!=side or q["index"]!=i or q["seed"]!=SIMULATION or not torch.equal(q["info"],v[-1])):
            raise ValueError("Supplemental observations do not match")
        parts.append((v,q["data"]))
    counts=coverage(side,torch.cat([v[-1] for v,_ in parts]))
    for v,extra in parts:
        adjust(key,v,extra)
    inputs,gains,fields,info=[torch.cat(a) for a in zip(*(v for v,_ in parts),strict=True)]
    for role,keep in (("L",info[:,0]<b.ROLES[side][0]),("U",info[:,0]>=b.ROLES[side][0])):
        n=counts[role]["packets"]
        scenes=(torch.bincount(info[keep,3]+1,minlength=7)[1:]*6).tolist()
        if scenes!=[n*6*w for w in ([4]*6 if uniform else [3,3,5,3,3,7])]:
            raise ValueError("Incorrect replay exposure")
        counts[role].update(scenes=scenes,unique=n*(18 if repeat else 24),min_views=18 if repeat else 24,
                            channel_only=n*18 if dose else 0,half_noise=n*18 if dose else 0,
                            repeated=n*36 if repeat else 0)
    return inputs.cuda(),gains.cuda(),fields.cuda(),info[:,1].cuda(),counts


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Incorrect dataset")
    if stage=="smoke":
        return prepare(side,0,True)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[-1]))
    folder=b.RUNS/RUN/side
    if stage=="score" and side=="wisig":
        from score import score
        metadata(side,key)
        return score(folder/key,side,key)
    if key!=first(key):
        raise ValueError("Only group leads can execute")
    keys=group(key)
    if stage=="train":
        parent.fit_group(side,keys,folder,bank(side,key),metadata,rule(key))
    elif stage=="predict":
        parent.predict_group(side,keys,folder,metadata,[rule(k) for k in keys])
    else:
        raise ValueError("Unsupported stage or scorer")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
