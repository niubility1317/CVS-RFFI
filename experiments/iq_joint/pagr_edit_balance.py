"""Zero-update PAGR-Net exports with separate gains for pre/post-decision edits."""
import torch
import btl1_adaptive as adaptive
from panel import PAGR_EDIT_ARMS as KEYS, PAGR_LCF_ARMS

# (TC1 increment, shared edit, final decision/field edit, adaptive mix).
# No per-dataset branch and no extra learned coefficients.
SOURCES = ("PGD0","PGD6","PGD12")
PLANS = (
    (.76,1.4,1.4,.5), (.84,1.4,1.4,.5), (.92,1.4,1.4,.5), (.96,1.4,1.4,.5),
    (.84,1.6,1.6,.5), (.92,1.6,1.6,.5), (1.,1.8,1.8,.5), (1.,2.,2.,.5),
    (.92,1.4,1.4,1.), (.92,1.6,1.6,1.), (1.,1.6,1.6,1.), (1.,1.8,1.8,1.),
    (.92,1.4,1.4,1.5), (1.,1.4,1.4,1.5), (1.,1.6,1.6,1.5), (1.,1.4,1.4,2.),
    *[(a,l,r,m) for a,m in ((1.,.5),(.9,.5),(1.,1.),(.9,1.))
      for l,r in ((1.,2.),(1.3,1.8),(1.8,1.3),(2.,1.))],
)
CONFIG = dict(zip(KEYS, ((k,*plan) for k in SOURCES for plan in PLANS), strict=True))
LCF_PLANS = tuple((alpha,left,right,mix)
                  for alpha in (1.04,1.12,1.2,1.28)
                  for left,right in ((.8,2.),(1.,2.25),(1.2,2.4),(1.4,2.15),(1.6,2.4),(2.,2.))
                  for mix in (.25,.5))
LCF_CONFIG = dict(zip(PAGR_LCF_ARMS,(("PGD0",*p) for p in LCF_PLANS),strict=True))
ALL_RECIPES = {**CONFIG,**LCF_CONFIG}


def group_keys(group):
    if group not in range(12):
        raise ValueError("Invalid gain group")
    return KEYS[group*8:group*8+8]


def render(parts, layer, recipe):
    y, vectors, x, _ = parts
    _, a, left, right, mix = recipe
    gains = x.new_tensor((0.,a-1.,left-1.,right-1.)) + mix*layer(x).clamp(-.6,.6)
    return y+(gains[:,:,None]*vectors).sum(1)


class EditBalance(adaptive.Adaptive):
    def __init__(self,key,n):
        super().__init__("BAG42",n)
        self.recipe = ALL_RECIPES[key]

    def forward(self,y):
        if y.ndim!=2 or y.size(1)!=self.n or y.dtype!=torch.complex64:
            raise ValueError("Wrong native input")
        return render(adaptive.packet(self,y),self.adjust,self.recipe)


@torch.no_grad()
def grouped(models,y):
    first = next(iter(models.values()))
    if any(m.recipe!=ALL_RECIPES[k] or m.recipe[0]!=first.recipe[0] for k,m in models.items()):
        raise ValueError("Mixed direct parents")
    parts = adaptive.packet(first,y)
    return {k:render(parts,m.adjust,m.recipe) for k,m in models.items()}
