"""Use the original shift direction with the projected proposals' exact edit doses."""

import argparse
import os
from pathlib import Path

import torch

from experiments.pamf_lora_main import unified_shift_tangent_source as parent
from experiments.pamf_lora_main.unified_final_residual_fusion import RMS_LIMIT
from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_shift_consensus import NativeShiftConsensus
from experiments.pamf_lora_main.unified_shift_tangent import projected_readouts


RUN = '20261202-phase1-unified-practical-tangent-dose-source-s2026122422-r01'
MODULE = 'experiments.pamf_lora_main.unified_shift_tangent_control'
STATUS = 'SOURCE_PRACTICAL_TANGENT_DOSE'
PARENT_COMMIT = '78ea867a92ce73b02bcd280dd5ca55c30ed06776'
READOUTS = ('whole_dose','local_dose')
MODES = (*parent.MODES,*READOUTS)
CONTROLS = ('full','half_strength_merge','shift_mean',*parent.READOUTS)
base, read, stage, route, GPUS = parent.base, parent.read, parent.stage, parent.route, parent.GPUS
MATCH_TOLERANCE = 1.e-6


def edit_rms(edit):
    return edit.abs().square().mean(-1, keepdim=True).sqrt()


def matched_readout(reference, proposal, projected):
    direction = proposal - reference
    size = edit_rms(direction)
    target = edit_rms(projected - reference)
    dose = torch.where(size > 0., target / size.clamp_min(1.e-20), 0.)
    wave = reference + dose * direction
    relative_error = (edit_rms(wave - reference) - target).abs() / rms(reference)
    return wave, (relative_error <= MATCH_TOLERANCE).all()


class NativeMagnitudeMatchedShift(NativeShiftConsensus):
    def cached_readouts(self, received, reference, alternate):
        proposal, _, valid = super().cached_readouts(received, reference, alternate)
        whole, local = projected_readouts(reference, proposal)
        a, matched_a = matched_readout(reference, proposal, whole)
        b, matched_b = matched_readout(reference, proposal, local)
        return a, b, valid & matched_a & matched_b


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable matched-dose control')
    return rt, project, root


def contract(code, side):
    return dict(status=f'{STATUS}_FIXED', code_commit=code, dataset=side, source_role='U_s',
                native_smoke=True, source_tx_reads=0, source_v_reads=0, target_reads=0,
                steps=0, fit_packets=0, rms_limit=RMS_LIMIT, parent_commit=PARENT_COMMIT,
                match_tolerance=MATCH_TOLERANCE)


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for matched doses')
    base.numerical_policy()
    _, ids, _ = route.joint.window_screen.source_with_spawn_path(rt,side)
    fixed, teacher = route.load_model(project,side,'cuda'), route.joint.source_teacher(rt,side,differentiable=False)
    anchor = stage.matched.stage.load_anchor(project,side)
    model = NativeMagnitudeMatchedShift(fixed,anchor).cuda().eval().requires_grad_(False)
    parent.shift.smoke(rt,project,side,ids,model,teacher)
    folder = root/side
    base.write(folder/'fit.json',contract(rt['code_commit'],side))
    origin = project/'runs'/parent.RUN
    if read(origin/'state.json')['status'] != f'{parent.STATUS}_SCORED':
        raise ValueError('Expected the complete frozen projection comparisons')
    controls = parent.frozen(origin,side,PARENT_COMMIT)
    base.predict(rt,project,folder,side,model,teacher,controls,parent.MODES,READOUTS,
                 reference_run=parent.RUN,case_log='TANGENT_DOSE_SOURCE_CASE')


def frozen(root, side, code):
    if read(root/side/'fit.json') != contract(code,side):
        raise ValueError('Expected fixed magnitude matching and real-source evidence')
    return stage.matched.frozen(root,side,code,modes=MODES,steps=0,cases=stage.VIEWS,count=stage.COUNT)


def score(runtime):
    rt, project, root = spec(runtime)
    base.write_scores(rt,project,root,STATUS,frozen,MODES,READOUTS,CONTROLS)


def dispatch(runtime):
    base.dispatch_run(runtime,spec,RUN,MODULE,STATUS,frozen,READOUTS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action',required=True)
    for action in ('dispatch','worker','score'):
        command = commands.add_parser(action)
        command.add_argument('runtime',type=Path)
        if action == 'worker':
            command.add_argument('side',choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('action')](**args)
