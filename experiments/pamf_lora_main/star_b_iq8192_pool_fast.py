"""Pool128 variant of the full-IQ STAR B accelerated run."""
from . import star_b_iq8192_fast as fast

if __name__ == '__main__':
    fast.configure(pool=True)
    fast.runner.main()
