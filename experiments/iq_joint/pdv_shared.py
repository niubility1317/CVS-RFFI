"""Share per-packet transforms in the frozen PDP3 / LCD3 deployment paths."""
import os
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
import action_value as av
import bindings as b
import candidate_benefit as cb
import twin_residual as twin
from fit import load, policy
from frozen_guide_run import FrozenStudy
from lcf_prune_run import benchmark, parent, stats
from panel import PANEL
from pdv_distill_run import ROOT as ORIGINAL, Recovery, validate_meta, p, old
from predict import decide

ROOT = b.RUNS / "20261221-phase1-pdv4-lcf1-shared-inference-wisig-lora-m4-r01"
ORIGIN = {"PDS3": "PDP3", "LCS3": "LCD3"}


class SharedSpectrum(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.base, self.edits = source.base, source.edits

    def forward(self, y):
        a, z, frame, features = cb.chart(self.base.prior, y)
        votes = self.base.value(features)
        steps = self.base.value.decide(votes)
        support = (votes[-1] >= 0).float().mean(0)
        anchor = cb.waveform(cb.move(frame, steps))
        waves = torch.stack((y, a, z, anchor), 1)
        scale = cb.power(anchor).mean(1, True).clamp_min(1.e-8).sqrt()
        received = cb.power(y).mean(1, True).clamp_min(1.e-8).sqrt()
        tokens = twin.tokens(torch.stack((y/received, anchor/scale, (a-anchor)/scale, (z-anchor)/scale), 1))
        candidates = [anchor]
        for editor in self.edits:
            h = editor.stem(tokens)
            fused = editor.fuse(torch.cat((h, editor.noise(h), editor.channel(h)), -1))
            adjustment = .5*editor.global_edit(fused.mean(1, True)).tanh()
            out = cb.waveform(cb.move(frame, (steps+adjustment).clamp(0., 1.)))
            if editor.free:
                out = out + .16*scale*twin.signal(editor.detail(fused).tanh())
            candidates.append(out)
        result = torch.stack(candidates, 1)
        ctx, local = cb.describe(result, waves, steps, support, features)
        return result, ctx, local


def project_all(dsp, z, fields):
    # d pack / d IQ is a permutation of real and imaginary parts at length 256.
    if dsp.n == 256:
        return [av.unpack(f) for f in fields]
    # Six independent copies produce six VJPs in one pass, without summing heads.
    # Each DSP normalization and frequency estimate is computed per copy.
    with torch.inference_mode(False), torch.enable_grad():
        u = z.detach().repeat(len(fields), 1).requires_grad_(True)
        projected = dsp(u)
        v = torch.cat(fields, 0)
        grad = torch.autograd.grad(projected, u, v)[0]
    return list(grad.chunk(len(fields), 0))


class SharedDirections(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.base, self.dsp, self.heads = source.base, source.dsp, source.heads

    @torch.no_grad()
    def forward(self, y):
        return self.from_baseline(y,self.base.baseline(y))

    @torch.no_grad()
    def from_baseline(self,y,z):
        yr, zr = av.rms(y), av.rms(z)
        raw, prior = self.dsp(y/yr), self.dsp(z)
        native = av.pack(y/yr), av.pack(z/zr)
        values = [net(raw, prior) if i >= 2 else net(*native) for i, net in enumerate(self.heads)]
        fields, prob, size = zip(*values, strict=True)
        gradients = [av.unpack(f) for f in fields[:2]] + project_all(self.dsp, z, fields[2:])
        vectors = torch.stack([v/av.energy(v).sqrt().clamp_min(1.e-15)[:, None] for v in gradients], 1)
        p = torch.stack([v.sigmoid() for v in prob], 1)
        a = torch.stack([v.clamp(-18., 0.) for v in size], 1)
        agreement = (vectors[:, ::2].conj()*vectors[:, 1::2]).real.mean(2)
        moves = av.variations(vectors * a.exp()[:, :, None] * zr[:, None])
        candidate = (z[:, None]+moves).flatten(0, 1)
        coded = torch.cat([self.dsp(t) for t in candidate.split(128 if self.dsp.n == 8192 else 2048)])
        return z, moves, av.observations(y, z, moves, raw, prior, coded, p, a, agreement)


def optimized(key, side):
    if key not in ORIGIN or side not in b.SIDES:
        raise ValueError("Invalid model or side")
    original = ORIGIN[key]
    folder = ORIGINAL / side / original
    validate_meta(original, side, b.read(folder/"frozen.json"))
    net = Recovery(original, b.N[side])
    srk = net.base.parent
    unit = srk.library.base.base.unit
    unit.spectral = SharedSpectrum(unit.spectral)
    srk.library = SharedDirections(srk.library)
    return load(folder/"final.pt", net).eval().requires_grad_(False)


@torch.no_grad()
def run(side):
    folder = ROOT / side
    folder.mkdir()
    for key in ORIGIN:
        (folder/key).mkdir()
    vanilla = parent(side).cuda()
    nets = {key: optimized(key, side).cuda() for key in ORIGIN}
    replay = {k: load(ORIGINAL/side/k/"final.pt", Recovery(k, b.N[side])).cuda() for k in ORIGIN.values()}
    current = nets["LCS3"].base.state_dict()
    if any(not torch.equal(t, current[k]) for k,t in nets["PDS3"].base.state_dict().items()):
        raise ValueError("Different base checkpoints")
    ref, exact, _ = b.get_reader(side)
    guard = FrozenStudy("FG04")
    guard.begin_reader(ref)
    wave = np.load(b.source_parent(side)/"R0"/(b.VIEWS[1]+".npy"), mmap_mode="r", allow_pickle=False)
    y = b.tensor(wave[:36, 0])
    if y.shape != (36, b.N[side]):
        raise ValueError("Wrong source packet shape")
    drift = {}
    for key, original in ORIGIN.items():
        model, initial = nets[key], replay[original]
        a, b0 = model(y), initial(y)
        torch.testing.assert_close(a[:1], model(y[:1]), atol=.001, rtol=.001)
        diff = (a-b0).abs().square().mean(1).sqrt()/av.rms(b0).flatten()
        if not diff.isfinite().all():
            raise FloatingPointError("Invalid projection")
        drift[key] = dict(max_relative_rms=float(diff.max()), mean_relative_rms=float(diff.mean()),
                         changed=int((decide(ref,exact(a),side)!=decide(ref,exact(b0),side)).sum()))
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS", side, drift, flush=True)
    measurements = benchmark({"PDV4": vanilla.parent, "LCF1": vanilla, **replay, **nets}, y, exact, ref, side)
    b.save(folder/"cost.json", dict(source=drift, measurements=measurements, n=32, warmup=4,
           gpu=torch.cuda.get_device_name(), peak_MiB=torch.cuda.max_memory_allocated()//2**20))
    for k, prior in ORIGIN.items():
        b.save(folder/k/"frozen.json", dict(side=side, key=k, origin=prior, **stats(nets[k]),
               checkpoint=str(ORIGINAL/side/prior/"final.pt"), steps=0, target_reads=0, U_label_reads=0))
    print("FROZEN", side, flush=True)
    data = {k:{} for k in ORIGIN}
    start = time.monotonic()
    batch = 32 if side == "lora" else 256
    for name, view, x, ids in b.observed(side, panel=True):
        records = {k:[] for k in ORIGIN}
        for i in range(0, len(x), batch):
            y = b.tensor(x[i:i+batch])
            raw = decide(ref, exact(y), side)
            a = nets["PDS3"](y)
            for k, z in (("PDS3", a), ("LCS3", nets["LCS3"].field(y, a))):
                pred = decide(ref, exact(z), side)
                change = (z-y).abs().square().mean(1).sqrt()/av.rms(y).flatten()
                records[k].append(torch.stack((raw, pred, change), 1).cpu())
        for k in ORIGIN:
            data[k][name+"__"+view] = np.asarray(torch.cat(records[k]).tolist(), dtype=np.float32)
            if view == "clean":
                data[k][name+"__ids"] = ids
        print("PREDICT", side, name, view, len(x), round(time.monotonic()-start, 2), flush=True)
    guard.end_reader(ref)
    for key, result in data.items():
        with (folder/key/"predictions.npz").open("xb") as f:
            np.savez_compressed(f, **result)
        b.save(folder/key/"complete.json", dict(side=side, arm=key, views=list(b.VIEWS),
               modes=["raw", "restored"], truth_read=False, panel=PANEL,
               shared_prediction_seconds=time.monotonic()-start))
    print("PREDICTIONS_FROZEN", side, flush=True)


def score_all(side):
    from score import load as scored, score, validate
    from score_coordinate_seeds import HISTORY
    from score_lcf_prune import compare
    sys.path.insert(0, str(b.SIM))
    from experiments.pamf_lora_main.data import TARGET
    archive = HISTORY/"official-target.zip" if side == "lora" else None
    groups = b.SPLITS if side == "wisig" else dict.fromkeys(TARGET, 2000)
    folder = ROOT / side
    outputs = {k:validate(folder/k, side, k, groups) for k in ORIGIN}
    baseline = {"PDS3": (p.RUN, "PDV4"), "LCS3": (old.RUN, "LCF1")}
    for k, (name, key) in baseline.items():
        previous, ids = validate(b.RUNS/name/side/key, side, key, groups)
        current, now = outputs[k]
        if not np.array_equal(current[:, :, 0], previous[:, :, 0]) or any(
                not np.array_equal(ids[g], now[g]) for g in groups):
            raise ValueError("Different source observations or order")
        _, truth, strata = scored(folder/k, side, k, archive)
        score(folder/k, side, k, archive)
        b.save(folder/k/"paired.json", compare(current, previous, truth, strata["rx"]))


if __name__ == "__main__":
    policy()
    stage, side = sys.argv[1:]
    if side not in b.SIDES:
        raise ValueError("Invalid domain")
    if stage == "score":
        score_all(side)
    elif stage == "run":
        if side == "wisig":
            import rx_run
            rx_run.bind()
        run(side)
        subprocess.run([sys.executable, "-Bu", __file__, "score", side], check=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    else:
        raise ValueError("Invalid stage")
