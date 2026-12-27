"""Folded correction with a matched channel-only training target."""
import torch
import frame_guard as base
import folded_edit as folded
from folded_edit import PARENT,rms,wave_error,grouped
from panel import CHANNEL_TEACHER_ARMS as KEYS

CONFIG = dict(zip(KEYS,("half","channel","half_protected","channel_protected"),strict=True))


def group_keys(i):
    if i not in range(len(KEYS)):
        raise ValueError("Invalid teacher arm")
    return (KEYS[i],)


class Recovery(folded.Recovery):
    def __init__(self,key,backbone,n):
        if key not in CONFIG:
            raise ValueError("Wrong teacher model")
        super().__init__("FSV2",backbone,n)
        self.key = key


def target(wave,z):
    if len(wave)!=12 or len(z)!=26:
        raise ValueError("Expected twelve shared channels and two clean anchors")
    return torch.cat((wave,wave,z[-2:]))


def objective(k,*args):
    if k not in CONFIG:
        raise ValueError("Wrong source supervision")
    return base.objective("SFQ2" if k in KEYS[2:] else "SFQ0",*args)
