"""PACR candidate. Inference uses one source-specific bundle and a complex IQ tensor."""
import torch
from torch import nn


class ChirpTracker(nn.Module):
    """The parameter-free 1024-point consensus coordinates consumed by lora_gain."""
    def __init__(self):
        super().__init__()
        t = torch.arange(1024, dtype=torch.float64)/1e6
        self.register_buffer("chirp", torch.exp(2j*torch.pi*125000*(t.square()/.002048-t/2)).to(torch.complex64))

    @torch.no_grad()
    def track(self, x):
        z = torch.complex(x[:, :, 0], x[:, :, 1])
        t = torch.arange(1024, device=z.device)
        k = torch.fft.fft(z*self.chirp.conj(), n=8192).abs().argmax(-1)
        k = (k+4096) % 8192-4096
        angle = 2*torch.pi*k[..., None]*t/8192
        rot = self.chirp*torch.polar(torch.ones_like(angle), angle)
        w = z*rot.conj()
        slope = (w[..., 96:]*w[..., :-96].conj()).mean(-1).angle()/96
        angle = slope.clamp(-torch.pi/8192, torch.pi/8192)[..., None]*t
        rot = rot*torch.polar(torch.ones_like(angle), angle)
        w = z*rot.conj()
        dc = w.mean(-1, keepdim=True)
        q = (dc.squeeze(-1).abs().square()/w.abs().square().mean(-1).clamp_min(1e-8)).clamp(0, 1)
        rot = rot*torch.where(dc.abs()>1e-8, dc/dc.abs().clamp_min(1e-8), torch.ones_like(dc))
        return z*rot.conj(), rot, q


class Front(nn.Module):
    def __init__(self, length):
        super().__init__()
        from experiments.pamf_r65_four_route.stage_polyphase import StageDistilled
        from experiments.pamf_lora_main import pawr_split_private_directions as v
        if length not in (256, 8192):
            raise ValueError("Expected native packet length 256 or 8192")
        self.length = length
        self.timer = v.h.weak.sync.Timing()
        self.dura = StageDistilled()
        if length == 256:
            self.gain = v.q.dual.WiSigRealGain()
        else:
            self.gain = nn.Module()
            self.gain.tracker = ChirpTracker()
            self.gain.core = v.q.dual.PacketUNet(across_chirps=True, center=1024)
            self.gain.core.innovation = v.q.dual.SpectralInnovation(phase_aware=True)

    def forward(self, y, lag=None):
        from experiments.pamf_lora_main import pawr_split_private_directions as v
        if not y.is_complex() or y.ndim != 2 or y.shape[1] != self.length:
            raise ValueError("Contract mismatch in complex IQ")
        dual = v.q.dual
        if lag is None:
            lag = self.timer.predict(y)
        aligned = v.h.weak.sync.shift(y, lag, complete=False)
        if self.length == 8192:
            gm, g, (obs, rot, level) = dual.lora_gain(self.gain, aligned)
            dm, d = dual.dura_forward(self.dura, obs.reshape(-1, 256))[:2]
            dm, d = [dual.complex_from_frames(aligned, z.reshape_as(obs)-obs, rot, level) for z in (dm,d)]
        else:
            gm, g = self.gain(aligned)
            dm, d = dual.dura_forward(self.dura, aligned)[:2]
        return torch.stack((aligned, dm, d, gm, g), 1)


def features(y, t):
    # One packet only, with no session ID, channel, side or teacher features.
    z = torch.cat((y[:, None], t), 1)
    scale = z.abs().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    cues = []
    for h in (z/scale, (z-y[:, None])/scale[:, :1]):
        for lag in (1,2,5,16,20,32,64):
            a = (h[..., lag:]*h[..., :-lag].conj()).mean(-1)
            cues.extend((a.real, a.imag))
        cues.extend((h.abs().mean(-1), h.abs().std(-1), h.abs().amax(-1)))
    return torch.cat(cues, -1)


def pack(t):
    return dict(t=t, pair=t[:, (2,4)], allow=torch.ones(len(t), 2, dtype=torch.bool, device=t.device))


def candidates(v, t, heads, params):
    data = pack(t)
    answers = []
    for role in (0, 1):
        parts, _, _, scale = v.role_updates(data, role, heads, params)
        # Readout 2 is V18: signed orthogonal actions and marginal dose.
        answers.append((data["pair"][:, role]+parts[:, 2].sum(2).flatten(-2), scale[:, 2]))
    return [torch.stack(x, 1) for x in zip(*answers)]


def route(v, x, policy, y, corrected):
    score = v.d.r.estimate(policy, x, False).mean(-1)
    best, index = score.max(1)
    active = best > 0
    return torch.where(active[:, None], v.u.at(corrected, index), y), index, active


class Frozen:
    """Load the sole final file. No teacher, simulator, optimizer or predecessor."""
    def __init__(self, file, device="cpu"):
        from experiments.pamf_lora_main import pawr_split_private_directions as v
        model = torch.load(file, map_location="cpu", weights_only=True)
        if model["schema"] != "pacr_direct_1" or model["length"] != {"wisig":256,"lora":8192}[model["side"]]:
            raise ValueError("Mismatched source or bundle schema")
        self.v = v
        self.front = Front(model["length"])
        self.heads = nn.ModuleList([v.p.r.Recovery(), v.p.r.Recovery()])
        for module, key in ((self.front, "front"), (self.heads, "directions")):
            module.load_state_dict(model[key], strict=True)
            module.to(device).eval().requires_grad_(False)
        self.params = v.c.deploy(model["marginal"], device)
        self.policy = [tuple(w.to(device) for w in member) for member in model["policy"]]

    @torch.no_grad()
    def recover(self, y, *, diagnostics=False):
        t = self.front(y)
        x = features(y, t)
        corrected, levels = candidates(self.v, t, self.heads, self.params)
        out, index, active = route(self.v, x, self.policy, y, corrected)
        if diagnostics:
            return out, t, x, corrected, index, active, self.v.u.at(levels, index)*active
        return out

    __call__ = recover
