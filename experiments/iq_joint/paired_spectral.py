"""Fixed paired E1/J2 replications on two independently trained parents."""
RUN = "20261215-phase1-iq-spectrum-seeds-wisig-lora-m8-r15"
SEEDS = {"Z1": ("D10", 2026121562), "Z2": ("D20", 2026121563)}
FAMILY = {prefix + str(i): method for prefix in SEEDS
          for i, method in enumerate(("E1", "J2"), 1)}
ARMS = tuple(FAMILY)
