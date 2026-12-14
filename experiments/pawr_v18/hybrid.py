"""Single-source PAMF Hybrid and the matched post-sync practical channel for KRI."""
import sys
import json
from pathlib import Path
import importlib.util
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch.nn import functional as F

SEED = 2026122443
PARENT = "runs/20261112-phase1-pamf-tri-hybrid-contrast-m9-r01/F/source_rx_1-tri-hybrid-fusion_branch-s2026092701/source"
HYBRID = "20261112-phase1-pamf-tri-hybrid-contrast-m9-r01-release"
SCENES = ("practical_high", "practical_mid", "practical_low_suburban",
          "practical_high_urban", "practical_mid_urban", "practical_low_urban")


def initialize(base):
    release = base/"releases"/HYBRID
    c = json.loads((base/PARENT/"complete.json").read_text())["config"]
    sys.path.insert(0, str(release))
    from experiments.cric_dura_comparison.bootstrap import activate
    activate(c)
    return c


def model(c, device, classes):
    from experiments.cric_dura_comparison.f_train import arguments, original_config, class_dimension
    from experiments.cric_dura_comparison.f_model import install
    from experiments.cvs_phase1_stack.runtime import installed
    from experiments.pamf_paper_completion.model import structure
    c = dict(c, num_classes=classes)
    with class_dimension(c), installed(original_config(c["model_seed"])) as native:
        args = arguments(c, device)
        args.input_len = 256
        net = structure(install(native.build_baseline_model(args, device), c), c["paper_row"], c["model_seed"])
    return net.to(device)


def channel_init(base):
    global simulator
    path = base/"releases"/HYBRID/"code/leo_practical/channel.py"
    spec = importlib.util.spec_from_file_location("kri_simulator", path)
    simulator = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = simulator
    spec.loader.exec_module(simulator)


def replay(task):
    clean, scene, seed, session = task
    cfg = simulator.Config(fs_hz=6.25e6, fc_hz=2450e6, scenario=scene, processing_route="full",
                           mode="post_sync", equalization_enabled=False, reference_snr_db=30., boundary="reflect")
    hardware = simulator.receiver_for_session(cfg, SEED, session)
    stream = simulator.ChannelStream(cfg, seed, hardware)
    y, meta, trace = stream.process(clean, return_traces=True)
    if meta["channel_equalization_applied"]:
        raise ValueError("Unexpected EQ")
    signal = trace["pre_agc_signal"] * 10.**(meta["agc_gain_db"]/20.)
    return np.stack([y, signal]).astype(np.complex64)


def simulate(base, x, offset, session, scene=None):
    jobs = ((packet, scene or SCENES[(i+offset)%6], SEED+offset+i, session)
            for i, packet in enumerate(x))
    with ProcessPoolExecutor(5, initializer=channel_init, initargs=(base,)) as pool:
        return np.stack(list(pool.map(replay, jobs, chunksize=64)))


def iq(x, device):
    return torch.frombuffer(bytearray(np.ascontiguousarray(x, dtype=np.complex64).tobytes()),
                            dtype=torch.float32).view(*x.shape, 2).transpose(-1,-2).contiguous().to(device)


def features(net, x, style=None):
    from experiments.pamf_branch_training.relation import capture_branches
    core = net.core.id_backbone
    handles = []
    maps = {}
    def mix(module, inputs, y):
        if style is not None:
            ids, valid, weights, active = style[len(maps)]
            if active:
                mu, sd = y.detach().mean(-1, keepdim=True), (y.detach().var(-1, unbiased=False, keepdim=True)+1e-6).sqrt()
                w = (weights*valid)[:, None, None]
                y = y + w*((y-mu)*(sd[ids]/sd-1.)+mu[ids]-mu)
        maps[len(maps)] = y
        return y
    try:
        handles = [m.register_forward_hook(mix) for m in (core.time_down, core.t2.pool)]
        with capture_branches(core, net.sequence_pool, net.response_projection) as branches:
            joint = net.features(x)
    finally:
        for handle in handles:
            handle.remove()
    return net.classify_features(joint), joint, branches, maps


def objective(net, bank, epoch):
    from experiments.pamf_branch_training.relation import branch_relation_loss
    from experiments.pamf_physics_tri.packet_contrast import packet_contrast_loss
    from experiments.pamf_physics_tri.practical_gate import view_strength
    from experiments.pamf_physics_tri.recovery import branch_certificate
    from experiments.pamf_ssl_research.u_gradprotect_objective import protected_loss
    from experiments.cric_dura_comparison.f_model import contrast
    L, labels, period, U, group, physical = bank
    dev = L.device
    li = torch.cat([ids[torch.randperm(len(ids), device=dev)[:8]] for ids in labels])
    l, y, days = L[li], torch.bucketize(li, torch.arange(1,16,device=dev)*140, right=True), period[li]
    def loss(a, b, truth, mask):
        ce = lambda t: F.cross_entropy(t, truth, label_smoothing=.01, reduction="none")
        kl = ((a.softmax(1)-b.softmax(1))*(a.log_softmax(1)-b.log_softmax(1))).sum(1)*.5
        return ((.5*(ce(a)+ce(b))+kl)*mask).mean()
    def relation(views, truth, groups, ids, valid):
        return branch_relation_loss(views, truth, groups, ids, valid, single_receiver=False)[0]
    net.train()
    a, j, paths, maps = features(net, l)
    b, k, _, more = features(net, l)
    labeled = loss(a,b,y,torch.ones_like(y))+.05*(contrast(maps,y,days)[0]+contrast(more,y,days)[0])
    labeled = labeled+.025*relation(paths,y,days,li,torch.ones_like(y,dtype=torch.bool))
    if epoch <= 20:
        return labeled, 0, 0
    ui = torch.randperm(len(U), device=dev)[:256]
    u, when, sim = U[ui], group[ui], physical[ui]
    with torch.no_grad():
        net.eval()
        raw, _, before, _ = features(net, torch.cat((l,u)))
        _, _, after, _ = features(net, torch.cat((l,sim)))
        conf, pseudo = raw[len(l):].softmax(1).max(1)
        accept = conf >= .95
        _, cert = branch_certificate(before,after,y,days,when,pseudo,16,4)
        strength = view_strength(dict(schedule="taper",strength=.25),epoch)
        selected = accept & cert & (torch.arange(len(u),device=dev)%2==0) & (strength>0)
        echo = u + selected[:,None,None]*strength*(sim-u)
        same = (when[:,None]!=when[None,:]) & (pseudo[:,None]==pseudo[None,:]) & accept[:,None] & accept[None,:]
        ids = (torch.rand(same.shape,device=dev)*same).argmax(1)
        valid = same.any(1)
        style = [(ids,valid,torch.distributions.Beta(.1,.1).sample((len(u),)).to(dev),bool(torch.rand(())<.5))
                 for _ in range(2)]
    net.train()
    outputs = [features(net, z, style) for z in (u,u,echo,echo)]
    joint, paired, extra, rel = [], [], [], []
    for (logit, vector, branch, _), (_, altered, changed, _) in zip(outputs[:2],outputs[2:]):
        def pair(v,w):
            return packet_contrast_loss(v,w,pseudo,accept,selected)[0]
        paired.append(pair(vector,altered)+torch.stack([pair(branch[h],changed[h]) for h in branch]).mean())
        joint.append(relation({"joint":vector},pseudo,when,ui,accept))
        rel.append(relation(branch,pseudo,when,ui,accept))
        ext = net.classify_features(vector+.25*valid[:,None]*(vector-vector[ids].detach()))
        ce = lambda z: F.cross_entropy(z,pseudo,label_smoothing=.01,reduction="none")
        extra.append(((ce(ext)-ce(logit))*accept).mean())
    u_loss = .5*loss(outputs[0][0],outputs[1][0],pseudo,accept)
    u_loss += .5*loss(outputs[2][0],outputs[3][0],pseudo,accept)
    mean = lambda vals: torch.stack(vals).mean()
    u_loss = 6*(u_loss+.25*mean(extra)+.05*(mean(joint)+mean(paired))+.025*mean(rel))/1.25
    guarded = protected_loss(labeled,u_loss,[(n,p) for n,p in net.named_parameters() if p.requires_grad])[0]
    return guarded, int(accept.sum()), int(selected.sum())


def train(base, root, source, device="cuda"):
    c = initialize(base)
    old = model(c, device, 6)
    old.load_state_dict(torch.load(base/PARENT/"final_ssdg.pth",map_location="cpu")["model"])
    with torch.no_grad():
        assert old.eval().id_backbone.encoder(torch.randn(3,2,256,device=device)).shape==(3,6)
    del old
    torch.manual_seed(SEED)
    net = model(c,device,16).id_backbone.encoder
    assert sum(p.numel() for p in net.parameters())==234593
    print("NO_QUERY_SMOKE_OK",flush=True)
    load = lambda key: np.load(source/(key+".npy"),allow_pickle=False)
    labels = load("labels")
    order = labels.argsort()
    assert np.array_equal(labels[order],np.repeat(np.arange(16),140))
    u = load("U")
    p = simulate(base,u,0,"kri8/run1")
    tensor = lambda a: torch.tensor(a.tolist(),device=device)
    bank = (iq(load("L")[order],device),torch.arange(2240,device=device).view(16,140),
            tensor(load("L_period")[order]),iq(u,device),tensor(load("U_period")),iq(p[:,0],device))
    opt = torch.optim.Adam(net.parameters(),lr=.0002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,50,eta_min=2.e-6)
    history = []
    for epoch in range(1,51):
        stats = np.zeros(3)
        for step in range(79):
            opt.zero_grad(set_to_none=True)
            loss, accepted, physical = objective(net,bank,epoch)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite Hybrid loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            stats += [float(loss.detach()),accepted,physical]
        schedule.step()
        row = dict(epoch=epoch,loss=stats[0]/79,accepted=int(stats[1]),physical=int(stats[2]),
                   seen=79*256 if epoch>20 else 0)
        history.append(row)
        print(json.dumps(row),flush=True)
    torch.save(net.state_dict(),root/"hybrid.pt")
    (root/"hybrid.json").write_text(json.dumps(history))


if __name__=="__main__":
    train(*map(Path,sys.argv[1:]))
