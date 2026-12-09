"""Bind the immutable deployment overlay and the archived source-V reader."""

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
    sys.path[:0] = [str(release), str(archive), str(archive / 'code'), str(legacy), str(legacy / 'code')]
    from experiments import pamf_lora_main as package

    overlay = str(release / 'experiments' / 'pamf_lora_main')
    package.__path__.insert(0, overlay)
    runpy.run_module('experiments.pamf_lora_main.conditioned_iq_recovery_identity', run_name='__main__')


if __name__ == '__main__':
    main()
