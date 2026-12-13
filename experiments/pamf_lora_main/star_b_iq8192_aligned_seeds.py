"""Two independent confirmations of the designated LoRa STAR B model."""
from pathlib import Path
import sys

from . import star_b_iq8192_compact as compact
from . import native_iq_star_warm as warm

SEEDS = {compact.ALIGNED.replace("2026092702", str(s)): s for s in (2026092701, 2026092703)}


def configure(run_id):
    seed = SEEDS[run_id]
    compact.configure(aligned=True)
    runner = compact.runner
    runner.RUN = run_id
    runner.SEED = warm.SEED = warm.original.SEED = seed


if __name__ == "__main__":
    config = warm.base._read(Path(sys.argv[2]))
    configure(config["run_id"])
    if sys.argv[1] != "dispatch" and config["seed"] != compact.runner.SEED:
        raise ValueError("STAR job seed and run ID disagree")
    compact.runner.main()
