"""Bind the immutable deployment overlay and the archived source-V reader."""

from importlib import import_module
from pathlib import Path
import runpy
import sys


def main():
    if len(sys.argv) < 5:
        raise ValueError('Use: launch.py stage side project run_directory [options]')
    release = Path(__file__).resolve().parents[2]
    project = Path(sys.argv[3]).resolve()
    archive = project / 'releases' / '20261207-diagnostic-r168-branch-prefix-lora-wisig-s2026120744-r01-release'
    legacy = project / 'releases' / '20261206-phase1-shared-clean-teacher-lora-wisig-s2026120541-r98-release'
    wisig_reference = project / 'releases' / '20261125-phase1-wisig-native-fir-source-m4-r01-release'
    sys.path[:0] = [str(release), str(archive), str(archive / 'code'), str(legacy), str(legacy / 'code'),
                    str(wisig_reference)]
    # Older reader archives use list insertion to activate their frozen
    # modules, including when Python created an implicit namespace package.
    for name in ('experiments', 'experiments.pamf_lora_main', 'experiments.cric_dura_comparison',
                 'experiments.pamf_unrolled_restore'):
        frozen = import_module(name)
        frozen.__path__ = list(frozen.__path__)

    package = import_module('experiments.pamf_lora_main')
    overlay = str(release / 'experiments' / 'pamf_lora_main')
    package.__path__.insert(0, overlay)
    runpy.run_module('experiments.pamf_lora_main.conditioned_iq_recovery_identity', run_name='__main__')


if __name__ == '__main__':
    main()
