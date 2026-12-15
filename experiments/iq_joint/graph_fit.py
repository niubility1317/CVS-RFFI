"""Replicate N4/N5 using two independent parent and optimization seeds and FP32 graphs."""
RUN = "20261215-phase1-iq-graph-wisig-lora-m8-r21"
SEEDS = {"Y1": ("D10",2026121562),"Y2": ("D20",2026121563)}
FAMILY = {prefix+key:arm for prefix in SEEDS for key,arm in (("1","N4"),("2","N5"))}
ARMS = tuple(FAMILY)
