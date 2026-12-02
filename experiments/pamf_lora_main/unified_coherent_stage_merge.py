"""Tune a native stage merge with source-trained checkpoint agreement groups."""

import copy
from collections import defaultdict

import torch
from torch import nn
from torch.func import functional_call


GROUPS = 4


class StageCoefficients(nn.Module):
    """Per stage and per update-agreement group, fit mixture and strength."""

    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(2, GROUPS, 2))

    def forward(self):
        return self.logits.sigmoid()


class SelectedPath(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, received):
        return self.model.selected(received)


def agreement_groups(original, first, second):
    """Tie parameter rows from the same layer when they share the leading dimension."""
    a = torch.cat([(candidate-ref).reshape(_rows(ref),-1)
                   for ref,candidate in zip(original,first,strict=True)], dim=1)
    b = torch.cat([(candidate-ref).reshape(_rows(ref),-1)
                   for ref,candidate in zip(original,second,strict=True)], dim=1)
    power = a.square().sum(1).sqrt() * b.square().sum(1).sqrt()
    cosine = (a*b).sum(1) / power.clamp_min(1.e-20)
    return torch.bucketize(cosine, cosine.new_tensor((-.25,.25,.75)))


def _rows(tensor):
    return tensor.shape[0] if tensor.ndim else 1


class NativeCoherentStageMerge(nn.Module):
    """Fit just 16 scalars, then bake the resulting native tensors for inference."""

    def __init__(self, source, first, second):
        super().__init__()
        self.path = SelectedPath(source.eval().requires_grad_(False))
        self.mix = StageCoefficients()
        coarse, refinement = source.stage_layers()
        layout = {}
        groups = defaultdict(list)
        names = {id(t):key for key,t in self._named_tensors().items()}
        states = {}
        for index,layer in enumerate((*coarse,*refinement)):
            stage = int(index >= len(coarse))
            for part,value in layer.state_dict(keep_vars=True).items():
                key = f'{index}.{part}'
                layout[key] = names[id(value)]
                states[key] = value
                groups[(stage,index,part.rpartition('.')[0],_rows(value))].append(key)

        if set(states) != set(first) or set(states) != set(second):
            raise ValueError('Expected matched native source stage states')
        counts = torch.zeros(2,GROUPS,device=next(source.parameters()).device)
        self.slots = []
        for block,((stage,_,_,_),keys) in enumerate(groups.items()):
            root = [states[key] for key in keys]
            a,b = ([candidate[key].detach().to(value.device) for key,value in zip(keys,root,strict=True)]
                   for candidate in (first,second))
            for origin,left,right in zip(root,a,b,strict=True):
                if any(t.dtype != origin.dtype or t.shape != origin.shape or not bool(t.isfinite().all())
                       for t in (origin,left,right)) or not origin.is_floating_point():
                    raise ValueError('Unexpected source stage tensor')
            bucket = agreement_groups(root,a,b)
            counts[stage] += torch.bincount(bucket,minlength=GROUPS)
            self.register_buffer(f'bucket_{block}',bucket)
            for key,left,right in zip(keys,a,b,strict=True):
                slot = len(self.slots)
                self.register_buffer(f'first_{slot}',left)
                self.register_buffer(f'second_{slot}',right)
                self.slots.append((key,layout[key],stage,block))
        self.register_buffer('counts',counts)

    def _named_tensors(self):
        return dict(self.path.named_parameters()) | dict(self.path.named_buffers())

    def states(self, *, pooled=False):
        coefficients = self.mix()
        if pooled:
            occupied = self.counts / self.counts.sum(1,keepdim=True).clamp_min(1.)
            coefficients = (coefficients * occupied[...,None]).sum(1,keepdim=True).expand(-1,GROUPS,-1)
        origin = self._named_tensors()
        staged, native = {}, {}
        for slot,(key,name,stage,block) in enumerate(self.slots):
            base = origin[name]
            dose = coefficients[stage,getattr(self,f'bucket_{block}')].to(base.dtype)
            shape = (_rows(base),) + (1,)*(base.ndim-1) if base.ndim else ()
            ratio,strength = (value.reshape(shape) for value in dose.unbind(-1))
            mixed = torch.lerp(getattr(self,f'first_{slot}'),getattr(self,f'second_{slot}'),ratio)
            value = torch.lerp(base,mixed,strength)
            staged[key],native[name] = value,value
        return staged,native

    def forward(self, received):
        return functional_call(self.path,self.states()[1],(received,))

    @torch.no_grad()
    def folded(self, *, pooled=False):
        stages, _ = self.states(pooled=pooled)
        ready = copy.deepcopy(self.path.model)
        ready.trainable_stages().load_state_dict(stages,strict=True)
        return ready.eval().requires_grad_(False), {key:value.detach().cpu() for key,value in stages.items()}
