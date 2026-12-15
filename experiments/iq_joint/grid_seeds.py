"""Independent optimizer seeds for the fixed two- versus twelve-observation comparison."""
RUN = "20261215-phase1-iq-grid-seeds-wisig-lora-m8-r19"
SEEDS = {"Q1": ("D10",2026121562),"Q2": ("D20",2026121563)}
ARMS = tuple(prefix+k for prefix in SEEDS for k in ("1","2"))
