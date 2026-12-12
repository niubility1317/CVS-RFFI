"""Full-packet STAR B with per-preamble time-domain phase alignment."""
from . import star_b_iq8192_compact as compact

if __name__ == "__main__":
    compact.configure(aligned=True)
    compact.runner.main()
