"""Launch the same-domain dual native waveform study from an immutable overlay."""

from importlib import import_module
from pathlib import Path
import runpy
import sys


def main():
    project=Path(sys.argv.pop(1))
    release=Path(__file__).resolve().parents[2]
    root=project/'releases'
    ancestry=(root/'20261207-diagnostic-r168-branch-prefix-lora-wisig-s2026120744-r01-release',
              root/'20261206-phase1-shared-clean-teacher-lora-wisig-s2026120541-r98-release')
    reader=root/'20261125-phase1-wisig-native-fir-source-m4-r01-release'
    sys.path[:0]=[str(p) for p in (release,ancestry[0],ancestry[0]/'code',ancestry[1],ancestry[1]/'code',reader)]
    package='experiments.pamf_lora_main'
    for name in ('experiments',package,'experiments.cric_dura_comparison','experiments.pamf_unrolled_restore'):
        imported=import_module(name)
        imported.__path__=list(imported.__path__)
    import_module(package).__path__.insert(0,str(release/'experiments'/'pamf_lora_main'))
    runpy.run_module(f'{package}.packet_same_domain_dual',run_name='__main__')


if __name__=='__main__':
    main()
