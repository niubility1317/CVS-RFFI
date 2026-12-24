"""Independent fits on the frozen XEQ source-only bank; no parent weights."""
import sys
import torch
import cross_equalizer_run as prior
import edge_completion as q
from cross_equalizer_run import b, policy, load, size, direct, dispatch, dev, required

ROOT = b.RUNS/"20261224-phase1-iq-edge-completion-wisig-lora-m6-r01"


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Unknown completion study")
    return dict(prior.signature(side,"XEQ3"),key=k,recipe=list(q.CONFIG[k]),
                training_source=str(prior.ROOT/side),ridge=bool(q.CONFIG[k][0]))


def prepare(side):
    data = prior.ROOT/side
    info = b.read(data/"source.json")
    if (info["side"]!=side or info["packets"]!=4800 or info["pairs"]!=2400
            or info["target_reads"] or info["U_label_reads"]):
        raise ValueError("Incompatible U data or pair count")
    ids,parts = [],[]
    for j in range(prior.SHARDS):
        item = torch.load(str(data/("block"+str(j)+".pt")),map_location="cpu",weights_only=True,mmap=True)
        if item["side"]!=side or item["shard"]!=j or item["x"].shape!=(480,b.N[side]):
            raise ValueError("Wrong side or block")
        parts.append(item["x"][:,-256:].clone())
        ids.extend(item["ids"][0]+item["ids"][1])
    if len(set(ids))!=4800 or min(ids)<b.ROLES[side][0] or max(ids)>=sum(b.ROLES[side])-300:
        raise ValueError("Wrong training packet IDs")
    weights = q.ridge(torch.cat(parts))
    with (ROOT/side/"completion.pt").open("xb") as fp:
        torch.save(weights,fp)
    for k in ("ECP2","ECP1"):
        fit(side,k,True)
    b.save(ROOT/side/"source.json",dict(side=side,packets=4800,pairs=2400,
           target_reads=0,U_label_reads=0,reserved_MiB=torch.cuda.max_memory_reserved()//2**20))


def build(side,k):
    net = q.Recovery(k,b.N[side])
    if net.complete:
        coeff = torch.load(str(ROOT/side/"completion.pt"),map_location="cpu",weights_only=True)
        net.map_tail.copy_(coeff)
    return net


def fit(side,k,smoke=False):
    prior.fit(side,k,smoke,recipe=q,root=ROOT,metadata=signature,build=build)


def restore(side,k):
    d = ROOT/side/k
    meta = b.read(d/"frozen.json")
    if (any(meta.get(t)!=v for t,v in signature(side,k).items())
            or meta["file_bytes"]!=(d/"final.pt").stat().st_size):
        raise ValueError("Unexpected fit or model file")
    net = load(d/"final.pt",q.Recovery(k,b.N[side])).eval().requires_grad_(False)
    if any(meta[field]!=v for field,v in size(net).items()):
        raise ValueError("Wrong parameter count or buffers")
    return net


def tasks():
    jobs = []
    for side in ("lora","wisig"):
        jobs.append((side+"-prepare-source","prepare",["prepare",side,"source"],[],
                     [ROOT/side/"source.json",ROOT/side/"completion.pt"]))
        for k in reversed(q.KEYS):
            d = ROOT/side/k
            jobs.append((side+"-fit-"+k,"fit",["fit",side,k],[side+"-prepare-source"],[d/"frozen.json"]))
            jobs.append((side+"-predict-"+k,"predict",["predict",side,k],[side+"-fit-"+k],[d/"complete.json"]))
            jobs.append((side+"-score-"+k,"score",["score",side,k],[side+"-predict-"+k],[d/"paired.json"]))
    return jobs


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),6,"edge_completion_run.py","edge_completion_run.py",set,dev.Capacity(required))
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if [mode,side,key] not in [job[2] for job in tasks()]:
            raise ValueError("Unknown task")
        if mode=="score":
            dev.score_one(side,key,folder=ROOT,keys=q.KEYS)
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                prepare(side)
            elif mode=="fit":
                fit(side,key)
            else:
                direct.predict(side,q.KEYS.index(key),root=ROOT,recipe=q,loader=restore)
