"""Both branches in a pair see identical data and inherit the same source-only S3."""
import sys
from types import SimpleNamespace

from paired_spectral import RUN, ARMS, FAMILY, SEEDS
from replication_run import origin
from intervention import Intervened, intervention_loss, pair_views
from spectral import SpectralDual, spectral_loss, STEPS
from refine_run import main


def build_recipe(row):
    if row not in ARMS:
        raise ValueError(row)
    parent, seed = SEEDS[row[:2]]
    method = FAMILY[row]
    model, criterion = ((Intervened, intervention_loss) if method == "E1"
                        else (SpectralDual, spectral_loss))
    return SimpleNamespace(RUN=RUN, ARMS=(row,), SEED=seed, STEPS=STEPS,
                           parent=lambda side: origin(side, parent),
                           model=lambda key: model(FAMILY[key]),
                           loss=lambda net, key, *args: criterion(net, FAMILY[key], *args),
                           sample=pair_views, exposures=1)


if __name__ == "__main__":
    main(build_recipe("Z22" if sys.argv[1] == "smoke" else sys.argv[3]))
