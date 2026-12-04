"""Release and score the separately registered source-selected PL candidate."""
import argparse
from pathlib import Path

from . import ra_author_pl_delivery as delivery
from .ra_author_pl80 import RUN, VARIANTS


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest='kind', required=True)
    for command, fields in (('publish', ('repo', 'output', 'context', 'ssh-config')),
                            ('watch-score', ('submit', 'ssh-config', 'dataset', 'output'))):
        action = actions.add_parser(command)
        for field in fields:
            action.add_argument(f'--{field}', type=Path, required=True)
    arguments = vars(parser.parse_args())
    kind = arguments.pop('kind')
    if kind == 'publish':
        delivery.publish(**arguments, run_id=RUN, runner='experiments.pamf_lora_main.ra_author_pl80')
    else:
        delivery.watch_score(**arguments, run_id=RUN, variants=VARIANTS)
