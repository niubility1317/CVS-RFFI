"""Frozen BAG42 and three original PAMF readers per waveform, full paired evaluation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

RUN = "20261222-phase1-pagr-paper-wisig-lora-m6-r01"
BAG = "20261222-phase1-btl1-adaptive-wisig-lora-m48-r02"
PROJECT = Path("/home/szu2070436088/2510044040/CV-SincNet")
ROOT = PROJECT / "runs" / RUN
BASE = PROJECT / "releases" / (BAG + "-release")
HERE = Path(__file__).resolve().parent
SEEDS = (2026092701, 2026092702, 2026092703)
SIDES = ("wisig", "lora")
sys.path.insert(1, str(BASE))


def name(seed):
    if seed not in SEEDS:
        raise ValueError("Unregistered reader")
    return f"BAG42-s{seed}"


def check_freeze(info, side, seed):
    if (info["side"], info["arm"], info["seed"], info["restorer"], info["run"],
        info["panel"], info["truth_read"]) != (side, name(seed), seed, BAG, RUN, None, False):
        raise ValueError("Mismatched frozen row or population")


def readers(side):
    import bindings as b
    if side == "wisig":
        first, exact, _ = b.get_reader(side)
        yield SEEDS[0], first, exact
        from experiments.pamf_unrolled_restore import wisig_anchored_window_source as source
        for seed in SEEDS[1:]:
            row = f"main_split-repl-shuffled_time-3view-s{seed}"
            root = b.RUNS / b.WISIG_RUN
            cfg = b.read(root / "configs" / f"predict__{row}.json")
            if (cfg["run_id"], cfg["row_id"], cfg["model_seed"], Path(cfg["source_contract"]),
                Path(cfg["source_output"])) != (b.WISIG_RUN, row, seed, b.F0 / "source_contract.json",
                                               root / "F" / row / "source"):
                raise ValueError("Unexpected WiSig model or split")
            model, meta = source.tri.load_reader(cfg["source_output"], b.read(Path(cfg["source_contract"])), "cuda:0")
            if (meta["run_id"], meta["row_id"], meta["model_seed"]) != (b.WISIG_RUN, row, seed):
                raise ValueError("Mismatched WiSig checkpoint")
            yield seed, model.eval().requires_grad_(False), exact
    else:
        import e112_recovery as er
        rt = er.bind(b.PROJECT)
        if (er.SAT != "20261213-phase1-lora-pamf18-sat-m3-r02" or Path(rt["source_root"]) != b.FULL / "source"
                or er.api.DIRECT != "20261213-phase1-lora-five-direct-m15-r01"):
            raise ValueError("Unexpected LoRa source or evaluation cache")
        for seed in SEEDS:
            er.READER = seed
            model, exact, _ = er.teacher(b.PROJECT, rt)
            yield seed, model, exact


def paper_windows(*,only_view=None):
    import numpy as np
    import bindings as b
    from experiments.cric_dura_comparison.evaluation import handle
    cfg = b.wisig_config("predict")
    for group,count in b.SPLITS.items():
        source = Path(cfg["tests"][group]["views_root"])
        expected = b.RUNS/"20261023-phase1-practical-residual-full2x2-m600-r01"/"data"/"views"/("F0-"+group)
        if source != expected:
            raise ValueError("Wrong manuscript population")
        manifest, ids, idx = handle(source, cfg["classes"])
        if manifest["channel"] != "residual/post_sync/noeq" or len(ids) != count or idx is None:
            raise ValueError("Expected WiSig residual paper observations")
        for view in b.VIEWS:
            if only_view is not None and view!=only_view:
                continue
            path = Path(manifest["clean_ref"]) if view=="clean" else Path(manifest["observations_root"])/(view+".npy")
            x = np.load(path, mmap_mode="r", allow_pickle=False)
            if x.shape != (288000,2,256) or x.dtype != np.float32 or idx.max() >= len(x) or idx.min() < 0:
                raise ValueError("Wrong residual input dimensions")
            yield group,view,x[idx,0]+1j*x[idx,1],ids


def compute(side):
    import numpy as np
    import torch
    import bindings as b
    from btl1_adaptive_run import restore
    from fit import policy
    from predict import decide
    from iq_inverse import power
    policy()
    out = ROOT / side
    out.mkdir()
    net = restore(side, "BAG42").cuda()
    if sum(t.numel() for t in net.parameters()) != 559019:
        raise ValueError("Wrong PAGR-Net version")
    models = list(readers(side))
    if [s for s, _, _ in models] != list(SEEDS):
        raise ValueError("Incomplete reader matrix")
    with torch.no_grad():
        y = b.tensor(np.asarray(b.roles(side, "U_s")[0][:2]).copy())
        z = net(y)
        if z.shape != y.shape or not torch.isfinite(z).all():
            raise ValueError("Bad recovery output")
        for seed, model, exact in models:
            decide(model, exact(torch.cat((y, z))), side)
        b.save(out / "smoke.json", dict(seeds=SEEDS, target_reads=0, status="PASS"))
        print("SOURCE_SMOKE_PASS", side, SEEDS, flush=True)
        batch = 128 if side == "wisig" else 16
        started = time.monotonic()
        data = {s:{} for s in SEEDS}
        dataset = paper_windows() if RUN == RESIDUAL else b.observed(side, panel=False)
        for group, view, x, ids in dataset:
            n = b.SPLITS[group] if side == "wisig" else 2000
            if len(x) != n:
                raise ValueError("Not the full population")
            rows = {s:[] for s in SEEDS}
            for j in range(0, n, batch):
                y = b.tensor(x[j:j+batch])
                z = net(y)
                if not torch.isfinite(z).all():
                    raise FloatingPointError("Nonfinite IQ")
                pair = torch.cat((y,z))
                edit = (power(z-y).mean(1)/power(y).mean(1).clamp_min(1e-18)).sqrt()
                for seed, model, exact in models:
                    raw, fixed = decide(model, exact(pair), side).chunk(2)
                    rows[seed].append(torch.stack([raw,fixed,edit],1).cpu())
                if j % (batch * 128) == 0:
                    print("BATCH", side, group, view, j, n, flush=True)
            for seed in SEEDS:
                data[seed][group+"__"+view] = np.asarray(torch.cat(rows[seed]).tolist(), dtype=np.float32)
                if view == "clean" and ids is not None:
                    data[seed][group+"__ids"] = ids
            print("PREDICT", side, group, view, n, round(time.monotonic()-started,1), flush=True)
        for seed in SEEDS:
            folder = out / name(seed)
            folder.mkdir()
            with (folder / "predictions.npz").open("xb") as f:
                np.savez_compressed(f, **data[seed])
            b.save(folder/"complete.json",dict(side=side, arm=name(seed), seed=seed, run=RUN,
                   restorer=BAG, panel=None, views=list(b.VIEWS), modes=["raw","restored"],
                   truth_read=False, seconds=time.monotonic()-started))
    print("PREDICTIONS_FROZEN",side,flush=True)


def score_side(side):
    import bindings as b
    sys.path.extend([str(b.SIM),str(b.SIM/"code")])
    from score import score
    archive = b.RUNS / "20261217-phase1-iq-path-replay-wisig-lora-m40-r80-independent-scoring" / "official-labels" / "official-target.zip"
    for seed in SEEDS:
        check_freeze(b.read(ROOT/side/name(seed)/"complete.json"),side,seed)
    for seed in SEEDS:
        score(ROOT/side/name(seed), side, name(seed), archive if side=="lora" else None)
    print("SCORED_COMPLETE",side,flush=True)

STARS = ["20261222-phase1-lora-star-sg100-fresh50-s2026092701-r01","20261222-phase1-lora-star-sg100-fresh50-s2026092703-r01"]


ORIGINAL = ROOT
REPLAY = "20261222-phase1-pagr-paper-wisig-m3-r02"
RESIDUAL = "20261222-phase1-pagr-paper-residual-wisig-m3-r01"
for replay in (REPLAY, RESIDUAL):
    if HERE.name == replay+"-release":
        RUN, ROOT, SIDES, STARS = replay, PROJECT/"runs"/replay, ("wisig",), []


def free_cards(exclude):
    if RUN in (REPLAY, RESIDUAL):
        prior = json.loads((ORIGINAL/"state.json").read_text())
        exclude.update(gpu for _,gpu in prior["workers"].values() if gpu is not None)
        if RUN == RESIDUAL:
            exclude.update([1,4,7])  # Cards already assigned to the three running rows.
    def query(key, fields):
        text = subprocess.check_output(["nvidia-smi","--query-"+key+"="+fields,
                                       "--format=csv,noheader,nounits"],text=True)
        return [row.replace(" ","").split(",") for row in text.splitlines()]
    return sorted([(int(free),int(i)) for i,free in query("gpu","index,memory.free")
                   if int(i) not in exclude],reverse=True)


def dispatch():
    ROOT.mkdir(exist_ok=False)
    running, phases, failed = {}, dict.fromkeys((*SIDES,*STARS), "WAITING_GPU"), []
    def launch(side,stage,gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),
                   OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
        cmd = [sys.executable, "-Bu", str(HERE/"paper_main.py"),stage,side]
        if side in STARS:
            cmd = [sys.executable, "-Bu", str(HERE/"star_resume.py"), side, str(gpu)]
        with (ROOT/f"{side}-{stage}.log").open("x") as f:
            proc = subprocess.Popen(cmd,cwd=HERE,env=env,stdin=subprocess.DEVNULL,
                                    stdout=f,stderr=subprocess.STDOUT)
        running[side]=(proc,gpu)
        phases[side]=stage
        print(stage,side,proc.pid,gpu,flush=True)

    while True:
        for side,(proc,gpu) in list(running.items()):
            result=proc.poll()
            if result is None:
                continue
            del running[side]
            if result:
                failed.append([side,phases[side],result])
                phases[side]="FAILED"
            elif side in STARS:
                phases[side]="PREDICTIONS_FROZEN"
            elif phases[side]=="predict":
                launch(side,"score",None)
            else:
                phases[side]="SCORED_COMPLETE"
        if "WAITING_GPU" in phases.values():
            available=free_cards({gpu for proc,gpu in running.values() if gpu is not None})
            for side in (*STARS,*reversed(SIDES)):
                if side in SIDES and any(f[0] in SIDES for f in failed):
                    if phases[side]=="WAITING_GPU":
                        phases[side]="STOPPED"
                    continue
                if phases[side]!="WAITING_GPU":
                    continue
                if RUN == REPLAY:
                    available = [item for item in available if 2400<=item[0]<6500] or available
                if available and available[0][0]>={"lora":4400,"wisig":2400}.get(side,6500):
                    launch(side,"star" if side in STARS else "predict",available.pop(0)[1])
        state=dict(run=RUN,phases=phases,workers={k:[p.pid,g] for k,(p,g) in running.items()},failed=failed)
        pending=ROOT/"pending.json"
        pending.write_text(json.dumps(state))
        pending.replace(ROOT/"state.json")
        if not running and "WAITING_GPU" not in phases.values():
            break
        time.sleep(20)
    if failed:
        raise RuntimeError(failed)


if __name__=="__main__":
    if sys.argv[1:]==["dispatch"]:
        dispatch()
    else:
        stage,side=sys.argv[1:]
        if side not in SIDES:
            raise ValueError(side)
        {"predict":compute,"score":score_side}[stage](side)
