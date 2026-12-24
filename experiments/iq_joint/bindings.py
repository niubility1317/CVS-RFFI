"""Per-side native source, exact evaluation readers and immutable observed IQ."""
import json
import sys
from pathlib import Path
import numpy as np
import torch

PROJECT = Path("/home/szu2070436088/2510044040/CV-SincNet")
RUN = "20261215-phase1-iq-joint-resume-wisig-lora-s2026122611-r03"
RUNS = PROJECT/"runs"
ROOT = RUNS/RUN
LEGACY_PARENT = RUNS/"20261214-phase1-iq-joint-r0369-wisig-lora-s2026122611-r02"
PARENT = LEGACY_PARENT
RX_RUN = "20261215-phase1-iq-physical-rx-wisig-m24-r35"
WISIG_RUN = "20261027-phase1-pamf-repl-shuffled-views-m16-r02"
WISIG_ROW = "main_split-repl-shuffled_time-3view-s2026092701"
REL = PROJECT/"releases"
SIM = REL/"20261207-diagnostic-r168-oracle-target-lora-wisig-s2026120761-r02-release"
WREF = REL/"20261125-phase1-wisig-native-fir-source-m4-r01-release"
F0 = RUNS/"20261021-phase1-CRIC-DURA-comparison-m153-r02/data/F0"
FULL = REL/"20261122-phase1-lora-full-aligned-data-r01-release/data"
WFULL = RUNS/"20261123-phase1-wisig-r69-paired-main-m6-r01/full_views"
VIEWS = ("clean","practical_high","practical_mid","practical_low_suburban",
         "practical_high_urban","practical_mid_urban","practical_low_urban")
SPLITS = {"cross_rx":126000,"cross_both":42000}
SIDES = ("wisig","lora")
ARMS = ("R3","R6","R9")
SEED = 2026122611
N = {"lora":8192,"wisig":256}
CLASSES = {"lora":10,"wisig":6}
ROLES = {"lora":(2800,25200),"wisig":(6300,56700)}
PRETRAIN, CONTINUE = 12000, 6000


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(p, obj):
    with p.open("x",encoding="utf8") as f:
        json.dump(obj,f,allow_nan=False,ensure_ascii=False,indent=2)


def tensor(values):
    a = np.ascontiguousarray(values)
    # N607's legacy PyTorch may lack the NumPy tensor bridge.
    if a.dtype != np.complex64:
        raise TypeError(a.dtype)
    raw = torch.frombuffer(bytearray(a.tobytes()), dtype=torch.float32)
    return torch.view_as_complex(raw.reshape(*a.shape, 2)).cuda()


def storage_positions(file,role,declared):
    """Map each row of physical IQ storage to its own metadata. Never read U identities."""
    root = file.resolve().parent
    index = root/(role+"_index.npz")
    if not index.is_file():
        index = root/(role+"_metadata.npz")
    with np.load(index,allow_pickle=False) as values:
        stored = values["ids"]
    lookup = {sid:i for i,sid in enumerate(declared)}
    if (len(lookup)!=len(declared) or len(stored)!=len(declared)
            or stored.ndim!=1 or set(stored)!=set(lookup)):
        raise ValueError("IQ storage and role IDs must be in one-to-one correspondence")
    return np.array([lookup[sid] for sid in stored],dtype=np.int64)


def roles(side, role, *, labels=False):
    if side not in SIDES or role not in ("L_s","U_s") or (labels and role != "L_s"):
        raise ValueError("Only source L can expose identities")
    path = FULL/"source" if side=="lora" else F0
    cfg = read(path/("contract.json" if side=="lora" else "source_contract.json"))
    n = ROLES[side][role=="U_s"]
    with np.load(path/(role+"_metadata.npz"),allow_pickle=False) as meta:
        if (("y" in meta.files) != (role=="L_s") or n!=cfg["counts"][role]
                or meta["ids"].tolist()!=cfg["role_ids"][role]):
            raise ValueError("Source role, TX visibility or physical order differs")
        rx = meta["rx_i"].copy()
        y = meta["y"].copy() if labels else None
    if labels and set(y.tolist())!=set(range(CLASSES[side])):
        raise ValueError("Wrong source classes")
    file = path/(role+("_packets.npy" if side=="lora" else "_x.npy"))
    x = np.load(file,mmap_mode="r",allow_pickle=False)
    if side=="wisig":
        pos = storage_positions(file,role,cfg["role_ids"][role])
        rx = rx[pos]
        if labels:
            y = y[pos]
        x = x[:,0]+1j*x[:,1]
    if x.shape!=(n,N[side]) or x.dtype!=np.complex64 or len(np.unique(rx))!=5:
        raise ValueError("Unexpected native training packets")
    return x,rx,y


def held_ids(side):
    if side=="wisig" and PARENT==LEGACY_PARENT:
        # Preserve exactly the IQ positions set aside by the original source bank.
        # This historical order is only a selection key, never a receiver assignment.
        with np.load(F0/"U_s_metadata.npz",allow_pickle=False) as meta:
            rx = meta["rx_i"]
    else:
        _,rx,_ = roles(side,"U_s")
    rng = np.random.default_rng(SEED)
    return np.concatenate([rng.choice(np.flatnonzero(rx==r),60,replace=False) for r in np.unique(rx)])


def sim_imports():
    sys.path[:0] = [str(SIM),str(SIM/"code")]
    from experiments.pamf_lora_main import r168_shared_source_run as old
    old.bind_simulator(read(SIM/"runtime.json"))
    if tuple(old.VIEWS)!=VIEWS:
        raise ValueError("Wrong simulator views")
    return old


def get_reader(side):
    if side not in SIDES:
        raise ValueError("Unknown dataset")
    if side=="lora":
        import e112_recovery as er
        rt = er.bind(PROJECT)
        if (Path(rt["source_root"]) != FULL/"source" or tuple(er.views)!=VIEWS
                or er.SAT!="20261213-phase1-lora-pamf18-sat-m3-r02" or er.READER!=2026092702):
            raise ValueError("Incompatible LoRa contract")
        model,exact,project = er.teacher(PROJECT,rt)
        return model,exact,project
    sim_imports()
    from experiments.cric_dura_comparison.bootstrap import activate
    from experiments.pamf_lora_main.dura_real_gain_fit import activate_wisig_archive
    activate(read(SIM/"runtime.json"))
    activate_wisig_archive(WREF)
    from experiments.pamf_unrolled_restore import wisig_anchored_window_source as original
    rt=read(WREF/"runtime.json")
    cfg=wisig_config("predict")
    if (Path(rt["recognizer_run"])!=RUNS/WISIG_RUN or
            Path(cfg["source_contract"])!=F0/"source_contract.json" or
            Path(cfg["source_output"])!=RUNS/WISIG_RUN/"F"/WISIG_ROW/"source"):
        raise ValueError("WiSig reader does not match Main source")
    model=original.tri.reader_factory(rt).eval().requires_grad_(False)
    def prepare(z):
        return torch.view_as_real(z).transpose(1,2).contiguous()
    return model,prepare,prepare


def forward(model, data, side):
    if side=="lora":
        return model(data)
    h = model.features(data)
    return model.classify_features(h),h


def wisig_config(kind):
    # The archived reader shadows the newer dura_baseline package. Read the
    # same registered per-stage config without changing the active reader.
    if kind not in ("predict","score"):
        raise ValueError("Invalid WiSig stage")
    root=Path(read(SIM/"runtime.json")["recognizer_run"])
    cfg=read(root/"configs"/f"{kind}__{WISIG_ROW}.json")
    if (cfg["run_id"],cfg["row_id"],cfg["model_seed"])!=(WISIG_RUN,WISIG_ROW,2026092701):
        raise ValueError("Unexpected historical Main split model binding")
    return cfg


def source_parent(side):
    if side not in SIDES:
        raise ValueError("Unknown dataset")
    path=PARENT/side
    if PARENT==RUNS/RX_RUN:
        meta=read(path/"bank.json")
        if side!="wisig" or (meta["side"],meta["L"],meta["U"],meta["target_reads"],meta["U_label_reads"],
            meta["same_receiver_pairs"],meta["held_receivers"])!=("wisig",6300,56400,0,0,31350,[60]*5):
            raise ValueError("Incorrect physical receiver bank")
        return path
    m=read(path/"base"/"frozen.json")
    if (m["side"],m["stage"],m["seed"],m["steps"],m["target_reads"],m["U_label_reads"],
        m["teacher"],m["parent"])!=(side,"base",SEED,PRETRAIN,0,0,False,None):
        raise ValueError("Incompatible dataset or base provenance")
    return path


def observed(side, *, panel=False, only_view=None):
    from panel import positions
    if side=="lora":
        import e112_recovery as er
        target=FULL/"target"
        er.full.target_contract(target)
        cache=RUNS/er.api.DIRECT/"full_iq"
        if read(cache/"complete.json")!=dict(receivers=list(er.api.TARGET),views=list(VIEWS[1:]),per_rx=2000,truth_read=False):
            raise ValueError("Unexpected LoRa test cache")
        for ordinal,rx in enumerate(er.api.TARGET):
            chosen=positions(side,ordinal,2000) if panel else None
            for view in VIEWS:
                if only_view is not None and view!=only_view:
                    continue
                x = er.full.native(target,rx,2000) if view=="clean" else np.load(
                    cache/f"{rx}-{view}.npy",mmap_mode="r",allow_pickle=False)
                if x.shape!=(2000,8192) or x.dtype!=np.complex64:
                    raise ValueError("Bad LoRa test observations")
                if panel:
                    yield rx,view,x[chosen],chosen
                else:
                    yield rx,view,x,None
    else:
        from experiments.cric_dura_comparison.evaluation import handle
        cfg = wisig_config("predict")
        for ordinal,(split,count) in enumerate(SPLITS.items()):
            manifest,ids,idx=handle(WFULL/split,cfg["classes"])
            if (len(ids)!=count or idx is None or manifest["channel"]!="full/post_sync/noeq"
                    or Path(manifest["observations_root"])!=WFULL):
                raise ValueError("Require registered Main Full")
            if panel:
                chosen=positions(side,ordinal,count)
                ids,idx=np.asarray(ids)[chosen],np.asarray(idx)[chosen]
            for view in VIEWS:
                if only_view is not None and view!=only_view:
                    continue
                path=Path(manifest["clean_ref"]) if view=="clean" else WFULL/(view+".npy")
                x=np.load(path,mmap_mode="r",allow_pickle=False)
                if x.shape!=(168000,2,256) or x.dtype!=np.float32 or idx.min()<0 or idx.max()>=len(x):
                    raise ValueError("Bad WiSig observation geometry")
                yield split,view,x[idx,0]+1j*x[idx,1],ids
