"""200-epoch STAR B full-IQ variant with pooled final features."""
from . import star_b_iq8192_e200 as shared


if __name__ == "__main__":
    shared.configure(shared.POOL_RUN, 128)
    shared.runner.main()
