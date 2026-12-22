"""Where does the waveform error survive? Source U replay only, no test data."""
import json

import torch
from torch.nn import functional as F
from cycle_posterior import PERIOD
from sfx5_mobile import phase_fit, rms
import twc_frequency_run as frequency
import twc_timing_run as timing


def energy(x):
    return x.abs().square().mean(1)


def repeat_fraction(x, period):
    pad = (-x.size(1)) % period
    views = F.pad(x, (0, pad)).unflatten(-1, (-1, period))
    valid = F.pad(torch.ones_like(x[:1].real), (0, pad)).unflatten(-1, (-1, period))
    count = valid.sum(1)
    total = (views.sum(1).abs().square()/count.clamp_min(1)).sum(1)
    return total/x.size(1)


@torch.no_grad()
def sample(side):
    if side == "wisig":
        import rx_run
        rx_run.bind()
    models = {"FRQ9": frequency.restore(side, "FRQ9"),
              "TSD0": timing.restore(side, "TSD0"), "TSD3": timing.restore(side, "TSD3")}
    ids = timing.prev.bank.r.bank.ids_for(side)
    rng = torch.Generator().manual_seed(timing.SEED)
    rows = []
    for j in (0, 3, 8, 11):
        store = timing.prev.source(side, j, ids)
        ix, _ = next(timing.prev.bank.batches(rng))
        data = {k: v[ix] for k, v in store["data"].items()}
        y = data["y"]
        n, period = y.size(1), PERIOD[y.size(1)]
        for key, net in models.items():
            estimate, logit = net.observe(y)
            out, obs, z, _, _ = net.details(y, estimate, logit)
            target = data["final"]
            scale = rms(target)
            err = (out-phase_fit(target, out))/scale
            err0 = (obs-phase_fit(target, obs))/scale
            errz = (z-phase_fit(target, z))/scale
            rotation = net.coordinates(estimate)
            stable = err*rotation.conj()
            native = (estimate-data["initial"])/rms(y)
            interior = energy(err[:, :-24])*(n-24)/n
            tail = energy(err[:, -24:])*24/n
            periodic = repeat_fraction(stable, period)
            power = energy(err)
            torch.testing.assert_close(power, interior+tail)
            assert (periodic <= power+1.e-6).all()
            values = dict(native=energy(native), observation=energy(err0), anchor=energy(errz),
                          output=power, interior=interior, tail=tail, periodic=periodic,
                          residual=power-periodic)
            for kind, sub in (("impaired", slice(0, 48)), ("clean", slice(48, None))):
                rows.append(dict(side=side, key=key, shard=j, condition=kind,
                                 observations=len(y[sub]), points=n, cycle=period,
                                 **{k: float(v[sub].mean()) for k, v in values.items()}))
    return rows


if __name__ == "__main__":
    torch.set_num_threads(2)
    print(json.dumps([r for side in ("lora", "wisig") for r in sample(side)]))
