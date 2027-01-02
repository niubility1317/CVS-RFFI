"""Per-registered-device native score ordering on the existing L-only episode."""
import torch
from torch.nn import functional as F

from . import boundary
from .source import read, require

BREPEL = '20261229-phase1-pamf-e75-long-open-wisig-m8-r44/brepel_e75'
CODE = '973ed094e7b1131c2aa4ae313322b57d603ef2dd'
PLANS = {f'{family}Col{loss}{suffix}_e75': [k, protect]
         for suffix, protect in (('', False), ('Guard', True))
         for family in ('tone', 'field') for loss, k in (('Pair', 432), ('Tail', 22))}
SCREENS = {key: ['field' if key.startswith('field') else 'tone', 'Flip', 1/16, 16]
           for key in PLANS}
COEFFICIENTS = [.162/16, .005, .015, 40., .01]
COLUMNS = ['column_own', 'column_impostor', 'column_pressure', 'column_violation',
           'column_loss', 'mentor_hit', 'mentor_shortfall', 'mentor_overlap',
           'mentor_cost', 'column_total']


def load_teacher(reader, root, parent, contract, seed):
    from .new_population import inspect, load_tail
    folder = root/'runs'/BREPEL
    state = inspect(folder, parent, seed, contract)
    cfg = read(folder/'source/complete.json')['config']
    require(cfg['code_commit'] == CODE and cfg['open_extension'] == 'brepel_e75'
            and cfg['step_offset'] == 11100 and cfg['real_seed'] == boundary.RADIO_SEED
            and set(state['thresholds']) == {'native'}, 'Expected the matched R44 brepel student')
    load_tail(reader, folder, parent)
    return reader, state['thresholds']['native']


@torch.no_grad()
def feature_table(reader, bank):
    require(not reader.training and not any(p.requires_grad for p in reader.parameters())
            and bank.shape == (6,15,6,2,5,2,256), 'Matched labeled source views required')
    z = torch.cat([reader.features(t) for t in bank.reshape(-1,2,256).split(128)])
    require(z.shape == (5400,160) and bool(z.isfinite().all()), 'Invalid teacher features')
    return z.reshape(6,15,6,2,5,160)


def compare(native, tau, k, anchor=None):
    """Each column has three measured queries. A negative cannot push its reference."""
    require(native.shape == (882,160) and k in (22,432), 'Unexpected conditional gallery')
    w, pull, repel, slope, margin = COEFFICIENTS
    z = F.normalize(native, dim=1)
    gallery = F.normalize(z[:30].reshape(6,5,160).mean(1), dim=1)
    real = (z[30:48] @ gallery.T).view(6,3,6)
    own = real.diagonal(dim1=0, dim2=2).T
    rival = real.masked_fill(torch.eye(6,dtype=torch.bool,device=z.device)[:,None,:], -torch.inf).amax(2)
    # All 432 probes are absent from this six-real gallery. The separate pOwn54
    # task also checks the first 72 in a gallery in which they are registered.
    outsider = z[90:522] @ gallery.detach().T
    if k < 432:
        outsider = outsider.topk(k, dim=0, sorted=False).values
    gap = outsider.T[:,None,:] + margin - own[:,:,None]
    rank = F.softplus(slope*gap).mean()
    ok = low = high = native.new_zeros(())
    if anchor is not None:
        mentor, mentor_tau = anchor
        require(mentor.shape == (48,160) and not mentor.requires_grad,
                'Frozen mentor on exactly the same measured packets required')
        ref_pos, ref_neg = boundary.scores(mentor)
        eligible = ref_pos > ref_neg
        ok = eligible.float().mean()
        low = slope * (F.relu((ref_pos-mentor_tau) - (own-tau))*eligible).mean()
        high = slope * F.relu((rival-tau) - (ref_neg-mentor_tau)).mean()
    kept = pull*low + repel*high
    loss = w*rank + kept
    return loss, torch.stack([own.mean(), outsider.mean(), torch.sigmoid(slope*gap).mean(),
                              (gap>0).float().mean(), w*rank, ok, low, high, kept, loss]).detach()


class Episode:
    def __init__(self, plan, teacher, references):
        require(plan in PLANS.values() and plan[1] == (teacher is not None),
                'Unexpected teacher or conditional plan')
        self.k, self.guarded = plan
        self.references = references
        if self.guarded:
            reader, self.threshold = teacher
            self.practical = feature_table(reader, references.real)
            self.clean = feature_table(reader, references.clean)

    def step(self, native, index, tau):
        anchor = None
        if self.guarded:
            item = self.references.plan[index]
            mentor = boundary.pack(self.practical, item)
            if self.references.mask[index]:
                s, a, _, g, _, _ = item
                mentor = torch.cat((self.clean[s,a,:,g].flatten(0,1), mentor[30:]))
            anchor = mentor, self.threshold
        return compare(native, tau, self.k, anchor)
