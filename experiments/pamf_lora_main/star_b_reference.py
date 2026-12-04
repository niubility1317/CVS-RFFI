"""Fixed WiSig STAR-RFFI B settings, independent of LoRa input adaptation.

The accompanying STAR source files are restored from Git commit
011577ca16839136a9931ef1c0094e8dd20d05d2, the WiSig B matrix release.
"""
from dataclasses import replace

from experiments.star_pamf_practical.training import RECIPE


def recipe():
    return replace(RECIPE, cross_rx_identity_weight=0.20, labeled_ce_floor=0.30)
