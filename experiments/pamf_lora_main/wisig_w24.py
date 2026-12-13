"""Same single PAMF reader for all LoRa W24 preprocessing and optimization rows."""
import argparse
from functools import partial
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, tensor, write
from . import wisig_w24_input as dsp
from .comparison import seed_all
from .data import TARGET
from .full_packet_data import LIMIT, COUNTS
from .full_packet_views import native, source_contract, target_contract
from .full_supervised import batches
from .packet_models import packet_tri
from .packet_runner import schedule
from .refine_runner import start
from .runner import activate
from .tri_clean95 import (cache_layout, clean_validation, fast_repl, labels,
                          scratch_repl_lr_factor, SEED, STEPS)
from .w24_fast import WarmGraph

RUN = '20261213-phase1-lora-pamf-wisig-w24-s2026092702-r01'
# Prior LoRa W24 budget, confidence rule, L anchor and full six-view REPL.
WARM, EPOCHS, U_BATCH = 96, 112, 16
VALIDATE = (32, 64, 96, 100, 104, 108, 112)
DEFAULT = dict(lr=.0003, wd=.0005, ordinary_std=.003, clean_anchor_weight=.5)
ROWS = {name: dict(DEFAULT, mode=name) for name in dsp.MODES}
ROWS['joint_lr'] = dict(ROWS['joint'], lr=.0006)
ROWS['joint_noise'] = dict(ROWS['joint'], ordinary_std=.015)
DETAIL_RUN = '20261213-phase1-lora-pamf-wisig-w24-detail-s2026092702-r01'
DETAIL_ROWS = {name:dict(DEFAULT,mode=name) for name in dsp.DETAIL}
TUNE_RUN = '20261213-phase1-lora-pamf-wisig-w24-tune-s2026092702-r01'
# The unperturbed 3e-4 cell is the existing detail/full run.
TUNE_ROWS = {
    'full_lr': dict(DETAIL_ROWS['full'], lr=.0006),
    'full_jitter': dict(DETAIL_ROWS['full'], warm_std=.06),
    'full_lr_jitter': dict(DETAIL_ROWS['full'], lr=.0006, warm_std=.06),
    'full_lr_strong': dict(DETAIL_ROWS['full'], lr=.0006, warm_std=.15),
}


LORA_PAMF = 'full_lr_strong'
SUPPLEMENT_RUN = '20261213-phase1-lora-pamf-full-lr-strong-m2-r01'
# The frozen 02 trial used 01 internally. Swap the first two backbone seeds
# so all three initializations differ without replacing the original 02 result.
BACKBONE_SEEDS = {2026092701:2026092702, 2026092702:2026092701, 2026092703:2026092703}
SUPPLEMENT_SEEDS = {f'{LORA_PAMF}-s{s}':s for s in BACKBONE_SEEDS if s != SEED}
SUPPLEMENT_ROWS = {name:TUNE_ROWS[LORA_PAMF] for name in SUPPLEMENT_SEEDS}


def row_seed(name):
    return SUPPLEMENT_SEEDS.get(name, SEED)


def matrix(rt):
    return {DETAIL_RUN:DETAIL_ROWS,TUNE_RUN:TUNE_ROWS,SUPPLEMENT_RUN:SUPPLEMENT_ROWS}.get(
        Path(rt['run_root']).name, ROWS)


def warm_input(x, row, gen):
    std = row.get('warm_std',0.)
    if std == 0.:
        return x
    return x + std*torch.randn(x.shape,generator=gen,device=x.device,dtype=x.dtype)


class Reader(torch.nn.Module):
    """Single original encoder and cosine head, with W24's fixed packet averaging."""
    def __init__(self, device, *, seed=SEED):
        super().__init__()
        self.encoder = packet_tri('packet_sup', device, backbone_seed=BACKBONE_SEEDS[seed]).encoder
        pool = self.encoder.sequence_pool
        if (sum(p.numel() for p in self.parameters()) != 233633
                or self.encoder.core.id_backbone.cls_head.weight.shape != (10, 160)
                or len(pool.views) != 3 or pool.output_projection.weight.shape != (160, 336)
                or any(view.window_order.tolist() != [0,5,3,6,2,1,4,7] for view in pool.views)):
            raise ValueError('Unexpected WiSig PAMF architecture or permutation')

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] not in (1,6,8) or x.shape[2:] != (2,256):
            raise ValueError('Expected complete 256-sample IQ blocks')
        h = self.encoder.features(x.flatten(0,1)).reshape(len(x),x.shape[1],160).mean(1)
        return self.encoder.classify_features(h), h


def source_inputs(rt, role, mode, count=None):
    source = Path(rt['source_root'])
    contract = source_contract(source)
    key, expected = cache_layout(384, dsp.ALL_CHIRPS, contract['protocol'],
                                 native_edges=True, edge_points=24)
    folder = Path(rt['fixed_clean_cache'])/key
    if read(folder/'complete.json') != expected:
        raise ValueError('Registered full W24 source cache required')
    meta = labels(source, contract, role)
    x = np.load(folder/f'{role}.npy', mmap_mode='r', allow_pickle=False)
    if x.shape != (COUNTS[role],8,2,432) or x.dtype != np.float32:
        raise ValueError('Wrong W24 source packet matrix')
    raw = x[:count]
    return np.concatenate([dsp.encode(raw[i:i+128], mode) for i in range(0,len(raw),128)]), meta


def smoke(rt):
    seed = row_seed(next(reversed(matrix(rt))))
    seed_all(seed)
    model = Reader('cpu',seed=seed)
    rows = {}
    modes = tuple(dict.fromkeys(row['mode'] for row in matrix(rt).values()))
    for mode in modes:
        inputs, (y,rx) = source_inputs(rt, 'L_s', mode, 64)
        norm = dsp.calibration(inputs)
        a = tensor(dsp.normalize(inputs, norm))
        model.eval()
        with torch.no_grad():
            scores, h = model(a[:4])
        if not torch.isfinite(scores).all() or h.shape != (4,160):
            raise ValueError('Invalid input smoke')
        rows[mode] = list(a.shape)
    # Force accepted pairs only on labeled source examples in this smoke.
    indices = next(batches(y, rx, np.random.default_rng(721)))[:8]
    source = Path(rt['source_root'])
    packet = native(source, 'L_s', len(y))[indices]
    example = next(reversed(matrix(rt)))
    row = matrix(rt)[example]
    mode = row['mode']
    raw = dsp.encode(dsp.aperture(packet), mode)
    xx = tensor(dsp.normalize(raw, dsp.calibration(raw)))
    yy, rr = tensor(y[indices]), tensor(rx[indices])
    if row.get('warm_std'):
        noisy = warm_input(xx,row,torch.Generator().manual_seed(seed+11))
        if torch.equal(noisy,xx) or not torch.isfinite(model(noisy)[0]).all():
            raise ValueError('Invalid L training jitter')
    lab, u, kept = fast_repl(model, xx, yy, rr, xx, rr, 1, row, force=yy)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    if kept != len(yy) or norm <= 0 or not torch.isfinite(lab+u):
        raise ValueError('Invalid W24 REPL smoke')
    buf = BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    clone = Reader('cpu',seed=row_seed(next(iter(matrix(rt)))))
    clone.load_state_dict(torch.load(buf, map_location='cpu', weights_only=True), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(model.eval()(xx)[0], clone.eval()(xx)[0])
    write(Path(rt['run_root'])/'smoke.json', dict(status='PASS', modes=rows, accepted=kept,
          parameters=sum(p.numel() for p in model.parameters()), target_reads=0, U_truth_reads=0))


def train(rt, name):
    if 'native_target_root' in rt or 'target_views' in rt:
        raise ValueError('Source training cannot receive target paths')
    t0 = time.monotonic()
    row = matrix(rt)[name]
    seed = row_seed(name)
    out = Path(rt['run_root'])/'F'/name
    out.mkdir(parents=True,exist_ok=False)
    write(out/'resolved.json',dict(row=row,seed=seed,backbone_seed=BACKBONE_SEEDS[seed],
          noise_seed=seed+11,warm=WARM,epochs=EPOCHS,U_batch=U_BATCH,
          initialization='scratch',parameters=233633,validation=list(VALIDATE)))
    seed_all(seed)
    f = Reader('cuda:0',seed=seed)
    seed_all(seed)
    l, (yn, rn) = source_inputs(rt, 'L_s', row['mode'])
    stats = dsp.calibration(l)
    np.savez(out/'normalization.npz', median=stats[0], scale=stats[1])
    def cuda(x):
        return tensor(x,'cuda:0')
    def iq(x):
        return cuda(dsp.normalize(x, stats))
    x, y, rx = iq(l), cuda(yn), cuda(rn)
    u, ur = source_inputs(rt, 'U_s', row['mode'])
    u, ur = iq(u), cuda(ur)
    v, (vy, vr) = source_inputs(rt, 'V', row['mode'])
    v, vy, vr = iq(v), cuda(vy), cuda(vr)
    ready = time.monotonic()
    opt = torch.optim.AdamW(f.parameters(),lr=row['lr'],weight_decay=row['wd'],fused=True)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt,partial(scratch_repl_lr_factor,
                   warm=WARM*STEPS,decay_end=EPOCHS*STEPS))
    rng = np.random.default_rng(721)
    gen = torch.Generator(device='cuda:0').manual_seed(seed)
    noise_gen = torch.Generator(device='cuda:0').manual_seed(seed+11)
    initial = clean_validation(f,v,vy,vr)
    write(out/'initial.json',dict(V=initial,prepare_seconds=ready-t0))
    started = time.monotonic()
    best = None
    step = 0
    graph = WarmGraph(f)
    with (out/'epochs.jsonl').open('x',encoding='utf8') as log:
        for epoch in range(1,EPOCHS+1):
            start_epoch = time.monotonic()
            f.train()
            joint = epoch > WARM
            if epoch == WARM+1:
                del graph
                torch.cuda.empty_cache()
            indices = cuda(np.concatenate(list(batches(yn,rn,rng)))).split(32)
            order = torch.randperm(len(u),device='cuda:0',generator=gen)[:STEPS*U_BATCH]
            sl, su, accepted = 0., 0., 0
            for i,pos in zip(indices,order.split(U_BATCH),strict=True):
                step += 1
                opt.zero_grad(set_to_none=True)
                if not joint:
                    lab = graph(warm_input(x[i],row,noise_gen),y[i])
                else:
                    lab, unlab, n = fast_repl(f,x[i],y[i],rx[i],u[pos],ur[pos],step,row)
                    su += float(unlab)
                    accepted += n
                torch.nn.utils.clip_grad_norm_(f.parameters(),5.,error_if_nonfinite=True)
                opt.step()
                scheduler.step()
                sl += float(lab)
            if step != STEPS*epoch:
                raise ValueError('Wrong W24 step count')
            rec = dict(epoch=epoch,step=step,L_loss=sl/STEPS,U_loss=su/STEPS,U_accepted=accepted,
                       U_seen=STEPS*U_BATCH if joint else 0,lr=opt.param_groups[0]['lr'],
                       update_seconds=time.monotonic()-start_epoch)
            if epoch in VALIDATE:
                validation = clean_validation(f,v,vy,vr)
                rec['V'] = validation
                if joint and (best is None or (validation['correct'],-validation['nll']) >
                              (best['correct'],-best['nll'])):
                    best = dict(validation,epoch=epoch)
                    torch.save(f.state_dict(),out/'best.pt')
            rec.update(elapsed=time.monotonic()-started, peak_mib=torch.cuda.max_memory_allocated()/2**20)
            log.write(json.dumps(rec,allow_nan=False)+'\n')
            log.flush()
            print('W24',name,epoch,step,rec.get('V',{}).get('correct'),accepted,round(rec['elapsed'],2),flush=True)
    f.load_state_dict(torch.load(out/'best.pt',map_location='cuda:0',weights_only=True),strict=True)
    training = clean_validation(f,x,y,rx)
    write(out/'complete.json',dict(status='SOURCE_FROZEN',row=name,seed=seed,steps=step,
          frozen=best,L=training,seconds=time.monotonic()-started,total_seconds=time.monotonic()-t0,
          U_truth_reads=0,target_reads=0,parameters=233633))


@torch.no_grad()
def predict(rt, name):
    root = Path(rt['run_root'])
    source = root/'F'/name
    state = read(source/'complete.json')
    seed = row_seed(name)
    if (state['status'] != 'SOURCE_FROZEN' or state['row'] != name or state['seed'] != seed
            or state['steps'] != EPOCHS*STEPS
            or state['target_reads'] or state['U_truth_reads']):
        raise ValueError('Only a complete source-frozen W24 row may predict')
    target = Path(rt['native_target_root'])
    target_contract(target)
    out = root/'predictions'/name
    out.mkdir(parents=True,exist_ok=False)
    f = Reader('cuda:0',seed=seed).eval()
    f.load_state_dict(torch.load(source/'best.pt',map_location='cuda:0',weights_only=True),strict=True)
    with np.load(source/'normalization.npz',allow_pickle=False) as p:
        stats = p['median'],p['scale']
    for rx in TARGET:
        x = native(target,rx,LIMIT)
        codes = []
        for i in range(0,LIMIT,128):
            data = dsp.encode(dsp.aperture(x[i:i+128]),matrix(rt)[name]['mode'])
            q = f(tensor(dsp.normalize(data,stats),'cuda:0'))[0]
            if not torch.isfinite(q).all():
                raise ValueError('Nonfinite prediction')
            codes.extend(q.argmax(1).tolist())
        np.save(out/f'{rx}__clean__direct.npy',np.asarray(codes,dtype=np.int16))
        print('FROZEN_RX',name,rx,len(codes),flush=True)
    write(out/'complete.json',dict(method=name,seed=seed,status='PREDICTIONS_FROZEN',
          target_truth_read=False,receivers=list(TARGET),per_receiver=LIMIT,views=['clean']))


def dispatch(rt):
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    state = root/'state.json'
    write(state,dict(status='SOURCE_SMOKE'))
    launch = partial(start,module=__spec__.name,extra_keys=('fixed_clean_cache',))
    try:
        if launch(rt,'smoke','all').wait():
            raise RuntimeError('Source smoke failed')
        write(state,dict(status='RUNNING'),exclusive=False)
        schedule(rt,[('chain',name) for name in matrix(rt)],
                 partial(start,module=__spec__.name,extra_keys=('fixed_clean_cache','native_target_root')))
        write(state,dict(status='PREDICTIONS_FROZEN',names=list(matrix(rt))),exclusive=False)
    except Exception as error:
        write(state,dict(status='FAILED',error=str(error)),exclusive=False)
        raise


def chain(rt, name):
    # Separate source and prediction processes. Each row keeps its assigned GPU.
    import os
    gpu = int(os.environ['CUDA_VISIBLE_DEVICES'])
    for kind in ('train','predict'):
        if kind == 'predict':
            rt['target_views'] = rt['native_target_root']
        keys = ('fixed_clean_cache',) if kind == 'train' else ('native_target_root',)
        if start(rt,kind,name,gpu,module=__spec__.name,extra_keys=keys).wait():
            raise RuntimeError(f'{kind} failed: {name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind',choices=('dispatch','chain','smoke','train','predict'))
    parser.add_argument('config',type=Path)
    parser.add_argument('name',nargs='?')
    args = parser.parse_args()
    rt = read(args.config)
    if args.kind == 'dispatch':
        dispatch(rt)
    elif args.kind == 'chain':
        chain(rt,args.name)
    else:
        activate(rt)
        if args.kind == 'smoke':
            smoke(rt)
        else:
            {'train':train,'predict':predict}[args.kind](rt,args.name)
