"""Direct entry point for an immutable N607 evidence-conditioned release overlay."""

from importlib import import_module
from pathlib import Path
import runpy
import sys


def main():
    if len(sys.argv)<6 or sys.argv[1] not in ('study','identity','oracle','consensus','direction_train','direction_identity','dose_train','gain_stack','gain_r69_lora','parallel_iq','parallel_formal','packet_cf','packet_policy','dose_ladder','anchor_confirm','scratch_joint','factorized_iq','supported_iq','pair_consistency','carrier_band','structure_fixed_dose'):
        raise ValueError('Pass study|identity|oracle|consensus, project root, then the selected entry point arguments')
    target, project=sys.argv[1],Path(sys.argv[2])
    release=Path(__file__).resolve().parents[2]
    archived=project/'releases'
    dependency=archived/'20261207-diagnostic-r168-branch-prefix-lora-wisig-s2026120744-r01-release'
    historical=archived/'20261206-phase1-shared-clean-teacher-lora-wisig-s2026120541-r98-release'
    reader=archived/'20261125-phase1-wisig-native-fir-source-m4-r01-release'
    sys.path[:0]=[str(p) for p in (release,dependency,dependency/'code',historical,historical/'code',reader)]
    package='experiments.pamf_lora_main'
    for name in ('experiments',package,'experiments.cric_dura_comparison','experiments.pamf_unrolled_restore'):
        owned=import_module(name)
        owned.__path__=list(owned.__path__)
    import_module(package).__path__.insert(0,str(release/'experiments'/'pamf_lora_main'))
    sys.argv[1:3]=[]
    module = {'direction_train':'directional_iq_study', 'direction_identity':'directional_iq_identity',
              'dose_train':'directional_iq_dose','gain_stack':'dura_gain_stack_study',
              'gain_r69_lora':'dura_gain_r69_lora_study', 'parallel_iq':'parallel_iq_study',
              'structure_fixed_dose':'structure_fixed_dose_study',
              'parallel_formal':'parallel_iq_formal', 'packet_cf':'packet_counterfactual', 'packet_policy':'packet_iq_policy','dose_ladder':'packet_dose_ladder','anchor_confirm':'packet_anchor_confirmation','scratch_joint':'scratch_joint_restore_study','factorized_iq':'factorized_iq_study','supported_iq':'supported_iq_study','pair_consistency':'source_pair_consistency_study','carrier_band':'carrier_band_iq_study'}.get(
        target, f'evidence_conditioned_{target}')
    runpy.run_module(f'{package}.{module}',run_name='__main__')


if __name__=='__main__':main()
