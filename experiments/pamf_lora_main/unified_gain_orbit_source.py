"""Score fixed reciprocal-gain restoration readouts on Practical source V only."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_parameter_merge_source as parent
from experiments.pamf_lora_main import unified_practical_merge_replication as replication
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_gain_orbit import GAIN, GROUPS, LIMIT, STRENGTH, NativeGainOrbit
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-practical-gain-orbit-source-s2026122141-r01'
MODULE = 'experiments.pamf_lora_main.unified_gain_orbit_source'
STATUS = 'SOURCE_PRACTICAL_GAIN_ORBIT'
GPUS = {'lora': 3, 'wisig': 7}
READOUTS = ('other', 'gain_up', 'gain_down', 'coarse_average', 'output_average', 'branch_agreement')
CANDIDATES = READOUTS[3:]
MODES = (*parent.MODES, *READOUTS)
RECIPE = dict(gain=GAIN, strength=STRENGTH, edit_rms_limit=LIMIT, agreement_groups=GROUPS)
SEED = 2026122141
stage, read, write, route = parent.stage, parent.read, parent.write, parent.route
validation = stage.matched.validation


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the immutable Practical reciprocal-gain source run')
    return rt, project, root


@torch.no_grad()
def smoke(rt, side, ids, orbit, fixed, anchor, teacher):
    fit_ids, _ = stage.cache.previous.fit_and_used(np.asarray(ids))
    clean, raw, clean_logits, raw_logits = stage.cache.load_fit(rt, side, fit_ids, torch.device('cuda'))
    size = stage.FIT_BATCH[side]
    raw = raw[:size]
    logits = teacher(torch.cat((clean[:size], raw)))
    torch.testing.assert_close(logits, torch.cat((clean_logits[:size], raw_logits[:size])), atol=1.e-5, rtol=1.e-5)
    expected = stage.pre.branch_waveform(fixed, raw, anchor)
    result = orbit.readouts(raw)
    torch.testing.assert_close(result.reference, expected, rtol=0, atol=0)
    sample = raw if side == 'lora' else pair(raw)
    deployed = orbit(sample)
    if deployed.shape != sample.shape or deployed.dtype != sample.dtype or not bool(result.valid):
        raise ValueError('Reciprocal-gain smoke violates the native contract')
    torch.testing.assert_close(deployed if side == 'lora' else complex_iq(deployed), result.branch_agreement, rtol=0, atol=0)
    edits = (wave - expected for wave in result[1:-1])
    ratios = torch.stack([delta.abs().square().mean(1).sqrt() / rms(expected).squeeze(1) for delta in edits])
    if not bool((ratios[-2:] <= LIMIT + 1.e-6).all()):
        raise ValueError('An output edit exceeded the registered native RMS cap')
    print('PRACTICAL_GAIN_ORBIT_SMOKE', side, 'PASS', flush=True)
    return dict(packets=size, native_shape=list(sample.shape[1:]), native_dtype=str(sample.dtype),
                median_relative_rms=dict(zip(READOUTS, ratios.median(1).values.cpu().tolist(), strict=True)))


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected the registered reciprocal-gain GPU')
    numerical_policy()
    _, ids, _ = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    fixed = route.load_model(project, side, torch.device('cuda'))
    anchor = stage.matched.stage.load_anchor(project, side)
    model = NativeGainOrbit(fixed, anchor).cuda().eval()
    smoke_proof = smoke(rt, side, ids, model, fixed, anchor, teacher)
    proof = dict(status=f'{STATUS}_FIXED', dataset=side, code_commit=rt['code_commit'], steps=0,
                 source_v_reads=0, source_tx_reads=0, target_reads=0, source_role='U_s',
                 reference=route.CONTROLS[side], recipe=RECIPE, control_run=parent.RUN,
                 backbone_run=route.parent.RUN, backbone_commit=route.PARENT_COMMIT, smoke=smoke_proof)
    write(root / side / 'fit.json', proof)

    def native_prediction(native):
        raw = complex_iq(native) if native.ndim == 3 else native
        result = model.readouts(raw)
        return result[1:]

    stage.predict_v(rt, project, side, fixed, anchor, READOUTS, teacher, modes=MODES,
                    cached_modes=parent.MODES, parent_run=parent.RUN,
                    parent_commit=replication.MERGE_COMMIT, parent_frozen=parent.frozen,
                    native_prediction=native_prediction)


def frozen(root, side, code):
    proof = read(root / side / 'fit.json')
    expected = dict(status=f'{STATUS}_FIXED', dataset=side, code_commit=code, source_role='U_s',
                    source_tx_reads=0, reference=route.CONTROLS[side], recipe=RECIPE, control_run=parent.RUN,
                    backbone_run=route.parent.RUN, backbone_commit=route.PARENT_COMMIT)
    if any(proof.get(key) != val for key, val in expected.items()):
        raise ValueError('Incomplete fixed native gain-stability recipe or model ancestry')
    return stage.matched.frozen(root, side, code, modes=MODES, steps=0, cases=stage.VIEWS, count=stage.COUNT)


def counts(reference, other, arms):
    both_wrong = ~reference & ~other
    varied = arms.any(1)
    indicators = dict(
        full_wrong=~reference,
        other_only_correct=~reference & other,
        both_original_wrong=both_wrong,
        new_repair_both_wrong=both_wrong & varied,
        no_original_or_candidate_correct=both_wrong & ~varied,
        full_correct_harmed_by_some=reference & (~arms).any(1),
    )
    return {key: mask.sum(-1).tolist() for key, mask in indicators.items()}


def coverage(prediction, truth, receivers):
    hits = prediction == truth[None, None, :]
    ref = hits[:, MODES.index('full')]
    other = hits[:, MODES.index('other')]
    bank = hits[:, [MODES.index(mode) for mode in READOUTS[1:]]]
    split_counts = {}
    for label, groups in (('by_receiver', receivers), ('by_transmitter', truth)):
        split_counts[label] = {str(group): counts(ref[:, groups == group], other[:, groups == group],
                                                   bank[:, :, groups == group]) for group in np.unique(groups)}
    return dict(cases=list(stage.VIEWS), overall=counts(ref, other, bank), **split_counts)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root / 'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Source truth requires two complete frozen predictions and independent CPU scoring')
    complete = {side: frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, receivers, days, prediction, errors) in complete.items():
        truth = validation.source_truth(project, side, ids, receivers)
        comparisons = {}
        for candidate in READOUTS[1:]:
            modes = ('full', 'half_strength_merge', candidate)
            columns = [MODES.index(mode) for mode in modes]
            result = summarize(prediction[:, columns], truth, receivers, days, modes, draws=2000, seed=SEED)
            passes = candidate in CANDIDATES and replication.panel.parent.stage.qualifies(result)
            comparisons[candidate] = dict(scores=result, passes=passes)
        cases = stage.matched.report_cases(prediction, truth, errors, modes=MODES, cases=stage.VIEWS)
        write(root / side / 'source-scores.json', dict(status=f'{STATUS}_SCORED', dataset=side, truth_last=True,
              target_reads=0, comparisons=comparisons, oracle_coverage=coverage(prediction, truth, receivers), cases=cases))


def dispatch(runtime):
    rt, _, root = spec(runtime)
    route.joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    atomic = route.joint.training.write_atomic
    try:
        for side in GPUS:
            frozen(root, side, rt['code_commit'])
        atomic(root / 'state.json', dict(status=f'{STATUS}_FROZEN', target_reads=0))
        with (root / 'score.log').open('x', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-u', '-m', MODULE, 'score', str(runtime)], check=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT)
        reports = {side: read(root / side / 'source-scores.json') for side in GPUS}
        if any(item['status'] != f'{STATUS}_SCORED' or not item['truth_last'] for item in reports.values()):
            raise ValueError('Missing independent source gain-orbit scoring')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root / 'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    passes = {mode: {side: item['comparisons'][mode]['passes'] for side, item in reports.items()}
              for mode in CANDIDATES}
    atomic(root / 'state.json', dict(status=f'{STATUS}_SCORED', truth_last=True, target_reads=0, passes=passes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    for name in ('dispatch', 'worker', 'score'):
        command = commands.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    arguments = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'score': score}[arguments.pop('operation')](**arguments)
