"""Use the same archived native execution modules as the frozen PAWR-Net."""

from importlib import import_module
from pathlib import Path
import runpy
import sys


def main():
    project = Path(sys.argv.pop(1))
    release = Path(__file__).resolve().parents[2]
    root = project / 'releases'
    parent = root / '20261210-phase1-same-domain-dual-branch-lora-wisig-s2026121151-r02-release'
    compressed = root / '20261210-phase1-pawr-structured-distill-lora-wisig-s2026121171-r02-release'
    route = root / '20261211-phase1-pawr-packet-branch-selector-lora-wisig-s2026121217-r02-release'
    r168 = root / '20261207-diagnostic-r168-branch-prefix-lora-wisig-s2026120744-r01-release'
    r98 = root / '20261206-phase1-shared-clean-teacher-lora-wisig-s2026120541-r98-release'
    reader = root / '20261125-phase1-wisig-native-fir-source-m4-r01-release'
    sys.path[:0] = [str(p) for p in (release, route, compressed, parent, r168, r168/'code', r98, r98/'code', reader)]
    package = 'experiments.pamf_lora_main'
    for name in ('experiments', package, 'experiments.cric_dura_comparison',
                 'experiments.pamf_unrolled_restore'):
        imported = import_module(name)
        imported.__path__ = list(imported.__path__)
    import_module(package).__path__[:0] = [str(p/'experiments'/'pamf_lora_main')
                                           for p in (release, route, compressed, parent)]
    runpy.run_module(f'{package}.pawr_identity_route_study', run_name='__main__')


if __name__ == '__main__':
    main()
