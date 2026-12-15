"""Matched optimization-seed repetitions of U1 versus U3."""
RUN = "20261215-phase1-iq-replicate-medium-wisig-lora-m8-r27"
SEEDS = {"F1": ("D10",2026121562),"F2": ("D20",2026121563)}
FAMILY = {prefix+key:"U"+key for prefix in SEEDS for key in ("1","3")}
ARMS = tuple(FAMILY)
