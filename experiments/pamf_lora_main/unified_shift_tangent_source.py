"""Measure phase and timing protection on the frozen practical shift proposals."""

import argparse
import os
from pathlib import Path

from experiments.pamf_lora_main import unified_shift_consensus_source as shift
from experiments.pamf_lora_main.unified_final_residual_fusion import RMS_LIMIT
from experiments.pamf_lora_main.unified_shift_consensus import OFFSET
from experiments.pamf_lora_main.unified_shift_tangent import NativeProjectedShift, SEGMENTS


RUN = '20261202-phase1-unified-practical-tangent-shift-source-s2026122421-r01'
MODULE = 'experiments.pamf_lora_main.unified_shift_tangent_source'
STATUS = 'SOURCE_PRACTICAL_TANGENT_SHIFT'
PARENT_COMMIT = 'd2455e4338f4b88457774a3ce4b773b2ec2557da'
READOUTS = ('whole_projection','local_projection')
MODES = (*shift.MODES,*READOUTS)
CONTROLS = ('full','other','half_strength_merge',*shift.READOUTS)
base, read, stage, route, GPUS = shift.base, shift.read, shift.stage, shift.route, shift.GPUS


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable shift projection run')
    return rt, project, root


def contract(code, side):
    return dict(status=f'{STATUS}_FIXED', code_commit=code, dataset=side, source_role='U_s',
                native_smoke=True, source_tx_reads=0, source_v_reads=0, target_reads=0,
                steps=0, fit_packets=0, offset=OFFSET, rms_limit=RMS_LIMIT, segments=SEGMENTS,
                parent_commit=PARENT_COMMIT)


def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected GPU for projected shift predictions')
    base.numerical_policy()
    _, ids, _ = route.joint.window_screen.source_with_spawn_path(rt, side)
    fixed, teacher = route.load_model(project,side,'cuda'), route.joint.source_teacher(rt,side,differentiable=False)
    anchor = stage.matched.stage.load_anchor(project, side)
    model = NativeProjectedShift(fixed, anchor).cuda().eval().requires_grad_(False)
    shift.smoke(rt,project,side,ids,model,teacher)
    folder = root/side
    base.write(folder/'fit.json', contract(rt['code_commit'],side))
    parent = project/'runs'/shift.RUN
    if read(parent/'state.json')['status'] != f'{shift.STATUS}_SCORED':
        raise ValueError('Expected the complete frozen unprojected shift controls')
    controls = shift.frozen(parent,side,PARENT_COMMIT)
    base.predict(rt,project,folder,side,model,teacher,controls,shift.MODES,READOUTS,
                 reference_run=shift.RUN,case_log='TANGENT_SHIFT_SOURCE_CASE')


def frozen(root, side, code):
    if read(root/side/'fit.json') != contract(code,side):
        raise ValueError('Expected fixed shift projections and smoke evidence')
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
