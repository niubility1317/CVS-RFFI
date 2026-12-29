"""Recompute the R67/R99/R120 family on delay-compensated public observations."""
from . import named_plane as old, named_support, six_response
from .named_plane import ARMS, PRIMARY, DEPTH, encode, verify_bound

SPACE = old.SPACE + '-crop24-v2'
VERSION = old.VERSION + '-crop24-v2'


def extract(raw, restored, encoder):
    return six_response.extract(raw, restored, encoder, aligned=True)


class Planes(old.Planes):
    version = VERSION


class Membership(old.Membership):
    space, version, backend = SPACE, VERSION, Planes


def bind_run(root, cfg):
    named_support.bind_run(root, cfg, arms=ARMS, controls=(0,1,2,3,4), space=SPACE)
