"""Original six-class E50 continuation. Synthetic open episodes and labeled source anchors."""
from contextlib import contextmanager
from pathlib import Path
import os
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .metrics import threshold
from .source import SEED, SOURCE_RUN, ORDER, RXS, DAYS, OLD, frozen, ground_context, read, require, simulate, source_rows, write
from .worker import SCENES, array

from .synthetic import TRAIN, HELD, N, Episodes, episodic, synthesize, score_features

from .synthetic import DELTA_ROWS, DifferenceEpisodes, difference_loss
from .synthetic import ENERGY_WEIGHTS, ENERGY_ROWS, FRESH, energy_loss
from . import boundary, protection, clean_geometry, field_teacher, reference_open, outsiders, relative, analytic_pool, membership, reciprocal, empirical, measured_pairs, native_rejection, support_channels, parent_geometry, brepel_pown, counterfactual, profile_screen, conditional_rank, matched_switch, many_radio, repeat_views, harmonic_open, twenty_ground, stage_harmonic, blind_residual, fine_identity, keep_correct

ROW_SEEDS={'repl02': 2026092702, 'weakpull02': 2026092702, 'repl03': 2026092703, 'weakpull03': 2026092703, 'vsmall': 2026092701, 'vsmallshuffle': 2026092701, 'vratio': 2026092701, 'vratioshuffle': 2026092701}
ROWS=list(ROW_SEEDS)
VIRTUAL=ROWS[4:]
REAL=['weakpull',*VIRTUAL]
DELTA_WEIGHT=.005
SEEDS36=dict.fromkeys(DELTA_ROWS,SEED)
ROW_SEEDS.update(SEEDS36)
PAIRED_ROWS=clean_geometry.ROWS+field_teacher.ROWS+reference_open.ROWS
EXTRA_ROWS=ENERGY_ROWS+boundary.ROWS+protection.ROWS+PAIRED_ROWS
ROW_SEEDS.update(dict.fromkeys(EXTRA_ROWS,SEED))


LONG_PLAN={'repl_e75': 'repl', 'brepel_e75': 'brepel', 'spool_e75': 'spool', 'r025_e75': 'r025', 'r100_e75': 'r100', 'rbare_e75': 'rbare', 'rnear_e75': 'rnear', 'rstrong_e75': 'rstrong'}
LONG_ROWS=list(LONG_PLAN)
TIMED_ROWS={n:[m+'_e75' for m in plans] for n,plans in reference_open.TIMED.items()}
LONG_PLAN.update({m+'_e75':m for m in reference_open.ALL_GUARDS})
ROW_SEEDS.update(dict.fromkeys(LONG_PLAN,SEED))
REPEAT={f'{m}_s{sd}_e75':(m,sd) for m in ('p60b','repl','p60a','p60c') for sd in (2026092702,2026092703)}
REPEAT_ROWS=list(REPEAT)
LONG_PLAN.update({r:m for r,(m,_) in REPEAT.items()})
ROW_SEEDS.update({r:sd for r,(_,sd) in REPEAT.items()})
EXPOSURE={m+'_e75':v for m,v in outsiders.MATRIX.items()}
EXPOSURE_ROWS=list(EXPOSURE)
RELATIVE={m+'_e75':v for m,v in relative.PLANS.items()}
RELATIVE_ROWS=list(RELATIVE)
EXPOSURE.update({r:[432,1728,0,0] for r in RELATIVE})
RECOVERY_ROWS=[m+'_e75' for m in relative.RECOVERY]
RELATIVE.update({m+'_e75':v[:3] for m,v in relative.RECOVERY.items()})
EXPOSURE.update({m+'_e75':[432,1728,0,v[3]] for m,v in relative.RECOVERY.items()})
TRACKED={m+'_e75':v for m,v in relative.TRAJECTORIES.items()}
ORDERED_ROWS={53:RELATIVE_ROWS,54:RECOVERY_ROWS,55:list(TRACKED)}
RELATIVE.update({m:[v[0],v[1],0] for m,v in TRACKED.items()})
EXPOSURE.update({m:[432,1728,0,v[2]] for m,v in TRACKED.items()})
LONG_PLAN.update(dict.fromkeys(RELATIVE,'p60b'))
ROW_SEEDS.update(dict.fromkeys(RELATIVE,SEED))
LONG_PLAN.update(dict.fromkeys(EXPOSURE_ROWS,'p60b'))
ROW_SEEDS.update(dict.fromkeys(EXPOSURE_ROWS,SEED))
NEGATIVE_REPEAT={f'{name}_s{sd}_e75':(name+'_e75',sd)
                 for name in ('track54','hard54','turnT','mix0') for sd in (2026092702,2026092703)}
NEGATIVE_ROWS=list(NEGATIVE_REPEAT)
ORDERED_ROWS[56]=NEGATIVE_ROWS
TRACKED.update({r:TRACKED[m] for r,(m,_) in NEGATIVE_REPEAT.items() if m in TRACKED})
RELATIVE.update({r:RELATIVE[m] for r,(m,_) in NEGATIVE_REPEAT.items() if m in RELATIVE})
EXPOSURE.update({r:EXPOSURE[m] for r,(m,_) in NEGATIVE_REPEAT.items()})
LONG_PLAN.update(dict.fromkeys(NEGATIVE_REPEAT,'p60b'))
ROW_SEEDS.update({r:sd for r,(_,sd) in NEGATIVE_REPEAT.items()})
WAVE={m+'_e75':p for m,p in analytic_pool.PLANS.items()}
ORDERED_ROWS[57]=list(WAVE)
for key in WAVE:
    LONG_PLAN[key]='p60b'
    ROW_SEEDS[key]=SEED
    TRACKED[key]=TRACKED['hard54_e75']
    RELATIVE[key]=RELATIVE['hard54_e75']
    EXPOSURE[key]=EXPOSURE['hard54_e75']
MEMBER={m+'_e75':p for m,p in membership.PLANS.items()}
ORDERED_ROWS[59]=list(MEMBER)
for key in MEMBER:
    LONG_PLAN[key]='p60b'
    ROW_SEEDS[key]=SEED
    TRACKED[key]=TRACKED['hard54_e75']
    RELATIVE[key]=RELATIVE['hard54_e75']
    EXPOSURE[key]=EXPOSURE['hard54_e75']
MEMBER_REPEAT={f'{name}_s{sd}_e75':(name+'_e75',sd)
               for name in ('pre18','bound18','pre0','post0') for sd in (2026092702,2026092703)}
MEMBER_ROWS=list(MEMBER_REPEAT)
ORDERED_ROWS[60]=MEMBER_ROWS
for key,(parent,sd) in MEMBER_REPEAT.items():
    for table in (MEMBER,TRACKED,RELATIVE,EXPOSURE,LONG_PLAN):
        table[key]=table[parent]
    ROW_SEEDS[key]=sd
SCENE_GUARD={k+'_e75':v[1:] for k,v in membership.GUARDS.items()}
ORDERED_ROWS[61]=list(SCENE_GUARD)
for key,values in membership.GUARDS.items():
    for table in (MEMBER,TRACKED,RELATIVE,EXPOSURE,LONG_PLAN,ROW_SEEDS):
        table[key+'_e75']=table[values[0]+'_e75']
GUARD_REPEAT={f'{name}_s{sd}_e75': (name+'_e75',sd)
              for name in ('pOwn54','pBoth54','pBoth162','bOwn54','bBoth54','bBoth162')
              for sd in (2026092702,2026092703)}
GUARD_ROWS=list(GUARD_REPEAT)
ORDERED_ROWS[63]=GUARD_ROWS
for key,(parent,sd) in GUARD_REPEAT.items():
    for table in (MEMBER,SCENE_GUARD,TRACKED,RELATIVE,EXPOSURE,LONG_PLAN):
        table[key]=table[parent]
    ROW_SEEDS[key]=sd
RECIPROCAL={m+'_e75':v for m,v in reciprocal.PLANS.items()}
ORDERED_ROWS[64]=list(RECIPROCAL)
ORDERED_ROWS[65]=ORDERED_ROWS[64]
for key in RECIPROCAL:
    for table in (MEMBER,TRACKED,RELATIVE,EXPOSURE,LONG_PLAN,ROW_SEEDS):
        table[key]=table['bound18_e75']
EMPIRICAL={k+'_e75':v for k,v in empirical.PLANS.items()}
ORDERED_ROWS[71]=list(EMPIRICAL)
for key in EMPIRICAL:
    for table in (MEMBER,SCENE_GUARD,TRACKED,RELATIVE,EXPOSURE,LONG_PLAN,ROW_SEEDS):
        table[key]=table['pOwn54_e75']
PAIRED_RADIOS={k+'_e75':v for k,v in measured_pairs.PLANS.items()}
ORDERED_ROWS[75]=list(PAIRED_RADIOS)
for name,vals in measured_pairs.PLANS.items():
    key=name+'_e75'
    parent=('tx' if vals[1]==1 else 'hyb')+('Pair' if name.endswith('G') else 'Base')+'_e75'
    for table in (EMPIRICAL,MEMBER,SCENE_GUARD,TRACKED,RELATIVE,EXPOSURE,LONG_PLAN,ROW_SEEDS):
        table[key]=table[parent]
NATIVE_REJECTION={k+'_e75':v for k,v in native_rejection.PLANS.items()}
ORDERED_ROWS[77]=list(NATIVE_REJECTION)
for key in NATIVE_REJECTION:
    for table in (PAIRED_RADIOS,EMPIRICAL,MEMBER,SCENE_GUARD,TRACKED,RELATIVE,EXPOSURE,LONG_PLAN,ROW_SEEDS):
        table[key]=table['fullRandG_e75']
MIXED_TRAINING={k+'_e75':v for k,v in support_channels.PLANS.items()}
ORDERED_ROWS[90]=list(MIXED_TRAINING)
for key,(style,refs,kind) in MIXED_TRAINING.items():
    for table in (EMPIRICAL,MEMBER,SCENE_GUARD,TRACKED,RELATIVE,EXPOSURE,LONG_PLAN,ROW_SEEDS):
        table[key]=table['joint54_e75']
    PAIRED_RADIOS[key]=[style,1,0]
    NATIVE_REJECTION[key]=[kind,.054]
GEOMETRY={k+'_e75':v for k,v in parent_geometry.PLANS.items()}
ORDERED_ROWS[95]=list(GEOMETRY)
for key in GEOMETRY:
    for table in (MIXED_TRAINING,NATIVE_REJECTION,PAIRED_RADIOS,EMPIRICAL,MEMBER,SCENE_GUARD,TRACKED,RELATIVE,EXPOSURE,LONG_PLAN,ROW_SEEDS):
        table[key]=table[parent_geometry.BASE+'_e75']
COMBINED=brepel_pown.PLANS
ORDERED_ROWS[108]=list(COMBINED)
for key in COMBINED:
    for table in (MEMBER,SCENE_GUARD,TRACKED,RELATIVE,EXPOSURE,LONG_PLAN,ROW_SEEDS):
        table[key]=table['pOwn54_e75']
EXCHANGE={**counterfactual.PLANS,**profile_screen.ROLES}
ORDERED_ROWS[128]=list(counterfactual.PLANS)
ORDERED_ROWS[142]=list(profile_screen.PLANS)
ORDERED_ROWS[152]=list(profile_screen.JOINT)
ORDERED_ROWS[162]=list(conditional_rank.PLANS)
ORDERED_ROWS[172]=list(matched_switch.PLANS)
ORDERED_ROWS[184]=list(many_radio.PLANS)
ORDERED_ROWS[196]=list(repeat_views.PLANS)
ORDERED_ROWS[208]=list(harmonic_open.PLANS)
ORDERED_ROWS[220]=list(twenty_ground.PLANS)
ORDERED_ROWS[232]=list(stage_harmonic.PLANS)
ORDERED_ROWS[244]=list(blind_residual.PLANS)
ORDERED_ROWS[256]=list(fine_identity.PLANS)
ORDERED_ROWS[268]=list(keep_correct.PLANS)
for key in EXCHANGE:
    for table in (MEMBER,SCENE_GUARD,TRACKED,RELATIVE,EXPOSURE,LONG_PLAN,ROW_SEEDS):
        table[key]=table['pOwn54_e75']
LONG_EPOCHS=25


def duration(row):
    return LONG_EPOCHS if row in LONG_PLAN else EPOCHS


def method(row):
    require(row in ROW_SEEDS,'Unregistered E50 continuation')
    if row in LONG_PLAN:
        return LONG_PLAN[row]
    return row if row in VIRTUAL or row in DELTA_ROWS or row in EXTRA_ROWS else row[:-2]


def parent_name(row):
    return f'main_split-repl-shuffled_time-3view-s{ROW_SEEDS[row]}'


EPOCHS=3
STEPS=222*EPOCHS
LR=2.e-5
WEIGHT=.00625
VIRTUAL_WEIGHT=.0025
SCALE=24.


def validate(cfg):
    ordered=cfg['rows'] in ORDERED_ROWS.values()
    if ordered or cfg['rows'] in (LONG_ROWS,REPEAT_ROWS,EXPOSURE_ROWS) or cfg['rows'] in TIMED_ROWS.values():
        selected={r:LONG_PLAN[r] for r in cfg['rows']}
        refs={v:reference_open.PLANS[v] for v in selected.values() if v in reference_open.ROWS}
        guard=cfg['rows']!=LONG_ROWS
        if guard:
            expected={m:reference_open.ALL_GUARDS[m] for m in selected.values() if m!='repl'}
            require(cfg['guard']==expected,'Invalid guard weights')
            if ordered or cfg['rows']==EXPOSURE_ROWS:
                if ordered:
                    require(cfg['relative']=={r:RELATIVE[r] for r in selected if r in RELATIVE} and cfg['support_seed']==relative.SUPPORT_SEED,
                            'Wrong reciprocal gallery plan')
                if cfg['rows']==ORDERED_ROWS[142]:
                    require(cfg['screen']==profile_screen.PLANS and cfg['screen_seed']==profile_screen.SEED
                            and cfg['screen_choices']==4,'Wrong L-only screening')
                if cfg['rows']==ORDERED_ROWS[152]:
                    require(cfg['screen']==profile_screen.JOINT and cfg['screen_seed']==profile_screen.SEED
                            and cfg['screen_choices']==[4,16], 'Wrong source joint selector')
                if cfg['rows']==ORDERED_ROWS[162]:
                    require(cfg['screen']==conditional_rank.SCREENS and cfg['screen_seed']==profile_screen.SEED
                            and cfg['screen_choices']==[16] and cfg['rank_teacher']==conditional_rank.BREPEL
                            and cfg['rank_plan']==conditional_rank.PLANS
                            and cfg['rank_coefficients']==conditional_rank.COEFFICIENTS,
                            'Wrong native rank packet or source teacher')
                if cfg['rows']==ORDERED_ROWS[172]:
                    require(cfg['switch_plan']==matched_switch.PLANS and cfg['screen']==matched_switch.SCREENS
                            and cfg['screen_choices']==[16] and cfg['screen_seed']==profile_screen.SEED
                            and cfg['switch_coefficients']==matched_switch.COEFFICIENTS
                            and cfg['virtual_support_seed']==membership.CHANNEL, 'Wrong paired native gallery')
                if cfg['rows']==ORDERED_ROWS[184]:
                    require(cfg['many_plan']==many_radio.PLANS and cfg['screen']==many_radio.SCREENS
                            and cfg['screen_choices']==[16] and cfg['screen_seed']==profile_screen.SEED
                            and cfg['many_coefficients']==many_radio.COEFFICIENTS, 'Wrong native radio matching')
                if cfg['rows']==ORDERED_ROWS[196]:
                    require(cfg['repeat_plan']==repeat_views.PLANS and cfg['screen']==repeat_views.SCREENS
                            and cfg['screen_choices']==[16] and cfg['screen_seed']==profile_screen.SEED
                            and cfg['repeat_seed']==repeat_views.SEED and cfg['repeat_views']==repeat_views.VIEWS,
                            'Unexpected source packet rotation')
                if cfg['rows']==ORDERED_ROWS[208]:
                    require(cfg['h_plan']==harmonic_open.PLANS and cfg['screen']==harmonic_open.SCREENS
                            and cfg['screen_choices']==[16] and cfg['screen_seed']==profile_screen.SEED
                            and cfg['h_coefficients']==harmonic_open.COEFFICIENTS
                            and cfg['h_branches']==list(harmonic_open.PARTS),'Wrong H construction')
                if cfg['rows']==ORDERED_ROWS[220]:
                    require(cfg['twenty_plan']==twenty_ground.PLANS and cfg['screen']==twenty_ground.SCREENS
                            and cfg['screen_choices']==[16] and cfg['screen_seed']==profile_screen.SEED
                            and cfg['twenty_coefficients']==twenty_ground.COEFFICIENTS
                            and cfg['twenty_donor_seed']==repeat_views.SEED and cfg['twenty_seed']==twenty_ground.SEED,
                            'Wrong K20 source enrollment or packet seed')
                if cfg['rows']==ORDERED_ROWS[232]:
                    require(cfg['stage_plan']==stage_harmonic.PLANS and cfg['screen']==stage_harmonic.SCREENS
                            and cfg['screen_choices']==[16] and cfg['screen_seed']==profile_screen.SEED
                            and cfg['stage_coefficients']==stage_harmonic.COEFFICIENTS
                            and cfg['stage_counts']==list(stage_harmonic.STAGES)
                            and cfg['twenty_donor_seed']==repeat_views.SEED and cfg['twenty_seed']==twenty_ground.SEED,
                            'Wrong source stage schedule or templates')
                if cfg['rows']==ORDERED_ROWS[268]:
                    require(cfg['keep_plan']==keep_correct.PLANS and cfg['keep_coefficients']==keep_correct.COEFFICIENTS
                            and cfg['screen']==keep_correct.SCREENS and cfg['screen_choices']==[16] and cfg['screen_seed']==profile_screen.SEED
                            and cfg['twenty_plan']=={r:[False,True]for r in keep_correct.PLANS}
                            and cfg['twenty_coefficients']==twenty_ground.COEFFICIENTS
                            and cfg['twenty_donor_seed']==repeat_views.SEED and cfg['twenty_seed']==twenty_ground.SEED,
                            'Expected the protected full K20 training plan')
                if cfg['rows']==ORDERED_ROWS[256]:
                    require(cfg['fine_plan']==fine_identity.PLANS and cfg['fine_slope']==fine_identity.SLOPE
                            and cfg['h_plan']=={k:[False,False] for k in fine_identity.PLANS}
                            and cfg['h_coefficients']==harmonic_open.COEFFICIENTS
                            and cfg['h_branches']==list(harmonic_open.PARTS) and cfg['screen']==fine_identity.SCREENS
                            and cfg['screen_choices']==[16] and cfg['screen_seed']==profile_screen.SEED,
                            'Expected HPool and the paired individual identification task')
                if cfg['rows']==ORDERED_ROWS[244]:
                    require(cfg['noise_plan']==blind_residual.PLANS and cfg['screen']==blind_residual.SCREENS
                            and cfg['noise_seed']==blind_residual.SEED and cfg['noise_gate']==blind_residual.CUT
                            and cfg['noise_read']=='U_s' and cfg['screen_choices']==[16] and cfg['screen_seed']==profile_screen.SEED
                            and cfg['stage_plan']=={r:[True,p[1]]for r,p in blind_residual.PLANS.items()}
                            and cfg['stage_coefficients']==stage_harmonic.COEFFICIENTS
                            and cfg['stage_counts']==list(stage_harmonic.STAGES)
                            and cfg['twenty_donor_seed']==repeat_views.SEED and cfg['twenty_seed']==twenty_ground.SEED,
                            'Only the original unlabeled residual task can use this roster')
                if cfg['rows'] in (ORDERED_ROWS[128],ORDERED_ROWS[142],ORDERED_ROWS[152],ORDERED_ROWS[162],ORDERED_ROWS[172],ORDERED_ROWS[184],ORDERED_ROWS[196],ORDERED_ROWS[208],ORDERED_ROWS[220],ORDERED_ROWS[232],ORDERED_ROWS[244],ORDERED_ROWS[256],ORDERED_ROWS[268]):
                    require(cfg['exchange']=={r:EXCHANGE[r] for r in selected} and cfg['counterfactual_draw']==counterfactual.DRAW
                            and cfg['soft_teacher']==counterfactual.TEACHER and cfg['parent_recipe']=='pOwn54'
                            and cfg['native_tau']=='E50_L_fixed' and cfg['role_tau']=='student_L_refresh'
                            and cfg['combination']=={r:[0,1] for r in selected},
                            'Wrong generator, teacher or role shift')
                if cfg['rows']==ORDERED_ROWS[108]:
                    require(cfg['combination']==COMBINED and cfg['stable_seed']==brepel_pown.SEED
                            and cfg['parent_recipe']=='pOwn54' and cfg['native_tau']=='E50_L_fixed',
                            'Incorrect native brepel or virtual profile contract')
                if cfg['rows']==ORDERED_ROWS[95]:
                    require(cfg['geometry']==GEOMETRY and cfg['geometry_base']==parent_geometry.BASE,
                            'Incorrect E50 angular reference')
                if cfg['rows'] in (ORDERED_ROWS[90],ORDERED_ROWS[95]):
                    require(cfg['support_channels']=={m:MIXED_TRAINING[m] for m in selected} and cfg['support_draw']==support_channels.DRAW,
                            'Unexpected channel assignment')
                if cfg['rows'] in (ORDERED_ROWS[77],ORDERED_ROWS[90],ORDERED_ROWS[95]):
                    require(cfg['native_rejection']=={r:NATIVE_REJECTION[r] for r in selected},'Incorrect native loss')
                if cfg['rows'] in (ORDERED_ROWS[75],ORDERED_ROWS[77],ORDERED_ROWS[90],ORDERED_ROWS[95]):
                    require(cfg['measured_pairs']=={r:PAIRED_RADIOS[r] for r in selected} and cfg['measured_seed']==measured_pairs.DRAW,
                            'Changed signal-space pairing plan')
                if cfg['rows'] in (ORDERED_ROWS[71],ORDERED_ROWS[75],ORDERED_ROWS[77],ORDERED_ROWS[90],ORDERED_ROWS[95]):
                    expected_seed=empirical.SEED if cfg['rows']==ORDERED_ROWS[71] else measured_pairs.DRAW
                    require(cfg['empirical']=={r:EMPIRICAL[r] for r in selected} and cfg['empirical_seed']==expected_seed,
                            'Wrong identity mixture or native guard')
                if cfg['rows'] in (ORDERED_ROWS[268],ORDERED_ROWS[256],ORDERED_ROWS[244],ORDERED_ROWS[232],ORDERED_ROWS[220],ORDERED_ROWS[208],ORDERED_ROWS[196],ORDERED_ROWS[184],ORDERED_ROWS[172],ORDERED_ROWS[162],ORDERED_ROWS[152],ORDERED_ROWS[142],ORDERED_ROWS[128],ORDERED_ROWS[108],ORDERED_ROWS[61],GUARD_ROWS,ORDERED_ROWS[71],ORDERED_ROWS[75],ORDERED_ROWS[77],ORDERED_ROWS[90],ORDERED_ROWS[95]):
                    require(cfg['scene_guard']=={r:SCENE_GUARD[r] for r in selected}, 'Wrong measured protection')
                if cfg['rows']==ORDERED_ROWS[64]:
                    require(cfg['reciprocal']==RECIPROCAL and cfg['pair_seed']==analytic_pool.START
                            and cfg['pair_tasks']==reciprocal.GROUPS,'Incorrect paired analytic task')
                if cfg['rows'] in (ORDERED_ROWS[268],ORDERED_ROWS[256],ORDERED_ROWS[244],ORDERED_ROWS[232],ORDERED_ROWS[220],ORDERED_ROWS[208],ORDERED_ROWS[196],ORDERED_ROWS[184],ORDERED_ROWS[172],ORDERED_ROWS[162],ORDERED_ROWS[152],ORDERED_ROWS[142],ORDERED_ROWS[128],ORDERED_ROWS[108],ORDERED_ROWS[59],MEMBER_ROWS,ORDERED_ROWS[61],GUARD_ROWS,ORDERED_ROWS[64],ORDERED_ROWS[71],ORDERED_ROWS[75],ORDERED_ROWS[77],ORDERED_ROWS[90],ORDERED_ROWS[95]):
                    require(cfg['member']=={r:MEMBER[r] for r in selected} and cfg['member_draw']==membership.DRAW and
                            cfg['member_channel']==membership.CHANNEL,'Wrong membership bank')
                if cfg['rows']==list(WAVE):
                    require(cfg['wave']==WAVE and cfg['wave_start']==analytic_pool.START and
                            cfg['wave_groups']==analytic_pool.POOLS,'Invalid analytic family bank')
                if any(r in TRACKED for r in selected):
                    require(cfg['track']=={r:(TRACKED[r][4] if r in TRACKED else 0) for r in selected} and
                            cfg['clean_fifths']=={r:(TRACKED[r][3] if r in TRACKED else 2) for r in selected},
                            'Unmatched L reference policy')
                else:
                    require(cfg['clean_fifths']==2,'Expected two clean fifths')
                require(cfg['exposure']=={r:EXPOSURE[r] for r in selected} and
                        cfg['profile_seed']==outsiders.RADIO and cfg['draw_seed']==outsiders.DRAW,
                        'Invalid outsider ratio or pool')
            else:
                require(cfg['stop_epoch_utc']==1798588080,'Invalid timed guard batch')
        require(cfg['methods']==selected and cfg['reference_plans']==refs and
                cfg['row_seeds']=={r:ROW_SEEDS[r] for r in selected} and
                cfg['model_seed']==(None if cfg['rows'] in (REPEAT_ROWS,NEGATIVE_ROWS,MEMBER_ROWS,GUARD_ROWS) else SEED) and
                cfg['source_run']==SOURCE_RUN and cfg['real_only']=='brepel' and
                cfg['real_weights']==boundary.WEIGHTS['brepel'][:2] and cfg['teacher_weight']==field_teacher.WEIGHTS['shigh' if guard else 'spool']
                and cfg['real_seed']==boundary.RADIO_SEED and cfg['scale']==boundary.SLOPE
                and cfg['reference_seed']==protection.REFERENCE_SEED and cfg['teacher']=='clean_12bin_STF'
                and cfg['fresh']==FRESH and cfg['virtual_test_seed']==HELD and cfg['virtual_devices']==N
                and (cfg['epochs'],cfg['steps'],cfg['total_epochs'],cfg['total_updates'])==(LONG_EPOCHS,5550,75,16650)
                and (cfg['epoch_offset'],cfg['step_offset'])==(50,11100)
                and (cfg['lr'],cfg['min_lr'])==(LR,1.e-6) and cfg['readouts']==['raw']
                and cfg['classification_output']=='native' and cfg['open_output']=='open'
                and cfg['secondary']=='fixed_parent_tau' and cfg['target_counts']==[126000,42000],
                'Expected original E50 followed by full 25-epoch paired extension')
        return
    if cfg['rows'] in (boundary.ROWS,protection.ROWS,clean_geometry.ROWS,field_teacher.ROWS,reference_open.ORIGINAL_ROWS):
        if cfg['rows']==reference_open.ORIGINAL_ROWS:
            require(cfg['reference_plans']==reference_open.ORIGINAL_PLANS and cfg['teacher']=='clean_12bin_STF'
                    and cfg['reference_seed']==protection.REFERENCE_SEED and cfg['real_weights']==[.005,.015]
                    and cfg['open_output']=='open' and cfg['classification_output']=='native','Wrong reference plan')
        elif cfg['rows']==field_teacher.ROWS:
            require(cfg['field_weights']==field_teacher.WEIGHTS and cfg['teacher']=='clean_12bin_STF'
                    and cfg['reference_seed']==protection.REFERENCE_SEED and cfg['real_weights']==[.005,.015],
                    'Incorrect short-field parameters')
        elif cfg['rows']==clean_geometry.ROWS:
            require(cfg['imitation_weights']==clean_geometry.WEIGHTS and cfg['teacher']=='original_E50_before_practical'
                    and cfg['reference_seed']==protection.REFERENCE_SEED and cfg['real_weights']==[.005,.015],
                    'Incorrect same-packet clean teacher')
        elif cfg['rows']==protection.ROWS:
            require(cfg['protection_weights']==protection.WEIGHTS and cfg['margin']==protection.MARGIN
                    and cfg['reference_seed']==protection.REFERENCE_SEED and cfg['real_weights']==[.005,.015],
                    'Incorrect parent protection')
        else:
            require(cfg['boundary_weights']==boundary.WEIGHTS,'Incorrect real episode objective')
        require(cfg['scale']==boundary.SLOPE and
                cfg['real_seed']==boundary.RADIO_SEED and cfg['source_run']==SOURCE_RUN and
                cfg['row_seeds']==dict.fromkeys(cfg['rows'],SEED) and cfg['model_seed']==SEED and
                (cfg['epoch_offset'],cfg['step_offset'],cfg['epochs'],cfg['steps'])==(50,11100,EPOCHS,STEPS)
                and (cfg['lr'],cfg['min_lr'])==(LR,1.e-6) and cfg['fresh']==FRESH and
                (cfg['virtual_seed'],cfg['virtual_test_seed'],cfg['virtual_devices'])==(TRAIN,HELD,N)
                and cfg['energy_floor']==1.e-5 and cfg['secondary']=='fixed_parent_tau' and
                cfg['readouts']==['raw'] and cfg['target_counts']==[126000,42000],'Incorrect boundary plan')
        return
    energy=cfg['rows']==ENERGY_ROWS
    if energy:
        require(cfg['fresh']==FRESH and cfg['energy_weights']==ENERGY_WEIGHTS and
                cfg['energy_floor']==1.e-5,'Wrong contrast weights or fresh devices')
    delta=cfg['rows']==DELTA_ROWS or energy
    expected=ENERGY_ROWS if energy else DELTA_ROWS if delta else ROWS
    require(cfg['source_run']==SOURCE_RUN and cfg['rows']==expected and cfg['model_seed']==SEED and
            cfg['row_seeds']=={r:ROW_SEEDS[r] for r in expected} and
            (cfg['direction_epsilon']==1.e-4 if delta else cfg['distance_floor']==1.e-5) and
            (cfg['epoch_offset'],cfg['step_offset'],cfg['epochs'],cfg['steps'])==(50,11100,EPOCHS,STEPS)
            and (cfg['lr'],cfg['min_lr'],cfg['weight'],cfg['scale'])==(LR,1.e-6,0. if delta else WEIGHT,SCALE) and
            (cfg['virtual_weight'],cfg['virtual_seed'],cfg['virtual_test_seed'],cfg['virtual_devices'])==
            (DELTA_WEIGHT if delta else VIRTUAL_WEIGHT,TRAIN,HELD,N) and cfg['secondary']=='fixed_parent_tau' and
            cfg['readouts']==['raw'] and cfg['target_counts']==[126000,42000],'Invalid E50 extension')


@torch.no_grad()
def native_features(reader,iq,device='cuda:0'):
    # Use the original published reader API, independent of internal branch return types.
    features=[]
    outputs=[]
    for start in range(0,len(iq),128):
        x=torch.utils.dlpack.from_dlpack(np.array(iq[start:start+128],copy=True,order='C')).to(device)
        z=reader.features(x)
        logits=reader.classify_features(z)
        require(z.shape==(len(x),160) and logits.shape==(len(x),6) and
                bool(torch.isfinite(z).all() and torch.isfinite(logits).all()),'Invalid original reader outputs')
        features.append(z)
        outputs.append(logits)
    return torch.cat(features),torch.cat(outputs)


def centers(z):
    require(z.shape==(6300,160) and not z.requires_grad,'Only frozen six-TX L_s embeddings')
    x=F.normalize(z,dim=-1).reshape(15,6,14,5,160)
    return F.normalize(x.mean(3),dim=-1).permute(2,0,1,3).contiguous()


def reference_indices(rx,day):
    # Domain index = 3 * position in (1,3,4,6,8) + position in (1,2,3).
    require(rx.shape==day.shape and rx.ndim==1,'Missing training metadata')
    r=rx.new_tensor(RXS).repeat_interleave(3)
    d=day.new_tensor(DAYS).repeat(5)
    eligible=(rx[:,None]!=r)&(day[:,None]!=d)
    require(bool((eligible.sum(1)==8).all()),'Wrong source RX or date')
    return eligible.nonzero(as_tuple=True)[1].reshape(len(rx),8)


def match(z,y,refs,tau):
    require(refs.shape==(len(y),8,6,160) and z.shape==(len(y),160) and not refs.requires_grad,
            'Wrong training references')
    scores=(F.normalize(z,dim=-1)[:,None,None,:]*refs).sum(-1)
    genuine=scores.gather(2,y[:,None,None].expand(-1,8,1)).squeeze(2)
    wrong=scores.masked_fill((torch.arange(6,device=y.device)==y[:,None])[:,None,:],-torch.inf).amax(2)
    pull=F.softplus(SCALE*(tau-genuine)).mean()
    repel=F.softplus(SCALE*(wrong-tau)).mean()
    unique=((genuine>=tau)&(wrong<tau)).float().mean()
    return pull,repel,torch.stack([genuine.mean(),wrong.mean(),unique,pull,repel]).detach()


def objective(mode,real,synthetic):
    require(mode in REAL and real is not None
            and (synthetic is not None)==(mode in VIRTUAL),'Wrong open supervision')
    return (WEIGHT*real+
            (VIRTUAL_WEIGHT*synthetic if synthetic is not None else 0))


@contextmanager
def extension(mode,bank,tau,stats,episodes):
    from experiments.cric_dura_comparison import f_train,t1_model
    old_args,old_hook=f_train.arguments,t1_model.hook

    def arguments(cfg,device):
        a=old_args(cfg,device)
        require(not a.from_scratch and not a.a1_scratch_only and not a.freeze_backbone and
                a.baseline_ckpt==str(Path(cfg['parent_source'])/'final_ssdg.pth'),
                'Original E50 and trainable backbone required')
        a.lr=LR
        a.phase1_lr_schedule='cosine'
        a.phase1_lr_min=1.e-6
        return a

    def hook(self,**kw):
        if mode in DELTA_ROWS or mode in EXTRA_ROWS:
            value,metrics=old_hook(self,**kw)
            reader=self.id_backbone.encoder
            reader.eval()
            try:
                if mode in reference_open.ROWS:
                    extra,summary=episodes.step(reader,len(stats),tau)
                    stats.append(summary)
                    return value+extra,metrics
                if mode in protection.ROWS or mode in PAIRED_ROWS:
                    iq,old=episodes.batch(len(stats))
                    criterion=(field_teacher.loss if mode in field_teacher.ROWS else
                               clean_geometry.loss if mode in clean_geometry.ROWS else protection.loss)
                    extra,summary=criterion(reader.features(iq),old,mode,tau)
                    stats.append(summary)
                    return value+extra,metrics
                z=reader.features(episodes.batch(len(stats)))
                if mode in boundary.ROWS:
                    extra,summary=boundary.boundary_loss(z,mode,tau)
                    stats.append(summary)
                    return value+extra,metrics
                delta,summary=energy_loss(z,mode) if mode in ENERGY_ROWS else difference_loss(z)
            finally:
                reader.train()
            extra=ENERGY_WEIGHTS.get(mode,DELTA_WEIGHT)*delta
            stats.append(torch.cat([summary,extra.detach().reshape(1)]))
            return value+extra,metrics
        # Reuse exactly the supervised As half already simulated by the original T1 hook.
        calls=[]
        simulator=self._cd_practical
        def capture(iq,meta,epoch,step):
            result=simulator(iq,meta,epoch,step)
            calls.append((iq.detach(),result.detach()))
            return result
        self._cd_practical=capture
        try:
            value,metrics=old_hook(self,**kw)
        finally:
            self._cd_practical=simulator
        step=kw['optimizer_step']
        y=kw['labels']
        use=(torch.arange(128,device=y.device)+step).remainder(2)!=0
        raw=kw['labeled_inputs'].detach()[use]
        require(len(calls)==1 and torch.equal(raw,calls[0][0]) and raw.shape==(64,2,256),
                'Extra U views or mispaired supervised As records')
        reader=self.id_backbone.encoder
        reader.eval()
        real=aux=None
        real_stats=raw.new_zeros(5)
        virtual_stats=raw.new_zeros(7)
        try:
            if mode in REAL:
                meta=kw['extra'][1]
                ix=reference_indices(meta['rx_i'].to(y.device)[use],meta['day_i'].to(y.device)[use])
                refs=bank[(step-1)%14,ix]
                real,_,real_stats=match(reader.features(calls[0][1]),y[use],refs,tau)
            if mode in VIRTUAL:
                z=reader.features(episodes.batch(len(stats)))
                aux,virtual_stats=episodic(z,ratio=mode.startswith("vratio"))
        finally:
            reader.train()
        extra=objective(mode,real,aux)
        stats.append(torch.cat([real_stats,virtual_stats,extra.detach().reshape(1)]))
        return value+extra,metrics

    hook._accepts_labeled_inputs=True
    f_train.arguments=arguments
    if mode!='repl':
        t1_model.hook=hook
    try:
        yield
    finally:
        f_train.arguments,t1_model.hook=old_args,old_hook


def fit(out,row,parent,reference,tau,source=None,reader=None,clean=None,soft_teacher=None,rank_teacher=None,noise=None):
    from experiments.cric_dura_comparison import f_train
    from experiments.pamf_repl_view_shuffle.source import installed,assert_structure
    previous=read(parent/'complete.json')
    old=previous['config']
    mode=method(row)
    epochs=duration(row)
    steps=222*epochs
    require(old['row_id']==parent_name(row) and old['model_seed']==ROW_SEEDS[row] and
             old['hard_pl_no_uas'] and old['ablation']=='F21' and
            old['source_rxs']==list(RXS) and old['source_days']==list(DAYS) and
            old['source_cache']==str(Path(old['source_contract']).parent),'Invalid source trajectory')
    cfg=dict(old,run_id=out.parent.name,row_id=row,output_root=str(out/'source'),parent_source=str(parent),
             segment_epochs=epochs,epoch_offset=50,step_offset=11100,open_extension=row,
             extension_lr=LR,extension_steps=steps)
    cfg.update(code_commit=os.environ['PAMF_EXTENSION_COMMIT'],parent_code_commit=old['code_commit'],
               epochs=50+epochs,trajectory=[20,10,20,epochs],optimizer_updates=11100+steps,
               extension_optimizer='fresh AdamW CENTER_UNITS',extension_scale=SCALE,extension_weight=WEIGHT if mode in REAL else 0,
               virtual_weight=ENERGY_WEIGHTS.get(row,DELTA_WEIGHT if row in DELTA_ROWS else VIRTUAL_WEIGHT if row in VIRTUAL else 0),virtual_seed=TRAIN,
               virtual_episodes=steps if row in VIRTUAL or row in DELTA_ROWS or row in ENERGY_ROWS else 0)
    if mode in reference_open.ROWS:
        amount,teacher=reference_open.PLANS[mode]
        cfg.update(reference_amount=amount,field_teacher=teacher,field_weight=field_teacher.WEIGHTS.get(teacher,0),
                   extension_scale=boundary.SLOPE,extension_weight=.005,repel_weight=.015,real_seed=boundary.RADIO_SEED,
                   virtual_seed=protection.REFERENCE_SEED,virtual_episodes=0 if teacher=='none' else steps)
        if mode in reference_open.ALL_GUARDS:
            cfg['guard']=reference_open.ALL_GUARDS[mode]
            cfg['extension_weight']=reference_open.real_pull(mode)
        if row in EXPOSURE:
            fifths=TRACKED[row][3] if row in TRACKED else 2
            track=bool(TRACKED[row][4]) if row in TRACKED else False
            cfg.update(track_l_threshold=track,exposure=EXPOSURE[row],clean_fifths=fifths,profile_seed=outsiders.RADIO,draw_seed=outsiders.DRAW)
            if row in RELATIVE:
                cfg.update(relative_weights=RELATIVE[row],support_seed=relative.SUPPORT_SEED)
            if row in WAVE:
                cfg.update(wave=WAVE[row],wave_start=analytic_pool.START,wave_groups=analytic_pool.POOLS)
            if row in EMPIRICAL:
                cfg.update(empirical=EMPIRICAL[row],empirical_seed=empirical.SEED)
            stage_plan=stage_harmonic.PLANS.get(row)
            if row in blind_residual.PLANS:
                plan=blind_residual.PLANS[row]
                require(noise is not None and plan[0]==noise.pair, 'Missing blind residuals')
                stage_plan=[True,plan[1]]
                cfg.update(noise_plan=plan,noise_seed=blind_residual.SEED,noise_gate=blind_residual.CUT,noise_read='U_s')
            if stage_plan is not None:
                cfg.update(stage_plan=stage_plan,twenty_seed=twenty_ground.SEED,stage_counts=list(stage_harmonic.STAGES),
                           stage_coefficients=stage_harmonic.COEFFICIENTS,twenty_donor_seed=repeat_views.SEED)
            twenty_plan=twenty_ground.PLANS.get(row)
            keep_plan=keep_correct.PLANS.get(row)
            if keep_plan is not None:
                twenty_plan=[False,True]
                cfg.update(keep_plan=keep_plan,keep_coefficients=keep_correct.COEFFICIENTS)
            if twenty_plan is not None:
                cfg.update(twenty_plan=twenty_plan,twenty_seed=twenty_ground.SEED,
                           twenty_coefficients=twenty_ground.COEFFICIENTS,twenty_donor_seed=repeat_views.SEED)
            h_plan=harmonic_open.PLANS.get(row)
            fine_plan=fine_identity.PLANS.get(row)
            if fine_plan is not None:
                h_plan=[False,False]
                cfg.update(fine_plan=fine_plan,fine_slope=fine_identity.SLOPE)
            if h_plan is not None:
                cfg.update(h_plan=h_plan,h_coefficients=harmonic_open.COEFFICIENTS,h_branches=list(harmonic_open.PARTS))
            repeat_plan=repeat_views.PLANS.get(row)
            if repeat_plan is not None:
                cfg.update(repeat_plan=repeat_plan,repeat_seed=repeat_views.SEED,repeat_views=repeat_views.VIEWS)
            many_plan=many_radio.PLANS.get(row)
            if many_plan is not None:
                cfg.update(many_plan=many_plan,many_coefficients=many_radio.COEFFICIENTS)
            switch_plan=matched_switch.PLANS.get(row)
            if switch_plan is not None:
                cfg.update(switch_plan=switch_plan,switch_coefficients=matched_switch.COEFFICIENTS,
                           virtual_support_seed=membership.CHANNEL)
            rank_plan=conditional_rank.PLANS.get(row)
            if rank_plan is not None:
                cfg.update(rank_plan=rank_plan,rank_coefficients=conditional_rank.COEFFICIENTS,
                           rank_teacher=conditional_rank.BREPEL if rank_plan[1] else None)
            screen=None
            if row in profile_screen.ALL:
                cfg.update(screen=profile_screen.ALL[row],screen_seed=profile_screen.SEED)
                screen=profile_screen.Screen(cfg['screen'],reader,clean)
            if row in EXCHANGE:
                cfg.update(exchange=EXCHANGE[row],counterfactual_draw=counterfactual.DRAW,
                           soft_teacher=counterfactual.TEACHER if EXCHANGE[row][2] else None,
                           combination=[0,1],fixed_native_tau=threshold(array(clean).reshape(15,6,70,160)))
            if row in COMBINED:
                cfg.update(combination=COMBINED[row],stable_seed=brepel_pown.SEED,
                           fixed_native_tau=threshold(array(clean).reshape(15,6,70,160)))
            if row in GEOMETRY:
                cfg.update(geometry=GEOMETRY[row],geometry_base=parent_geometry.BASE)
            if row in MIXED_TRAINING:
                cfg.update(support_channels=MIXED_TRAINING[row],support_draw=support_channels.DRAW)
            if row in NATIVE_REJECTION:
                cfg.update(native_rejection=NATIVE_REJECTION[row])
            if row in PAIRED_RADIOS:
                cfg.update(measured_pairs=PAIRED_RADIOS[row],measured_seed=measured_pairs.DRAW,
                           empirical_seed=measured_pairs.DRAW)
            if row in SCENE_GUARD:
                cfg.update(scene_guard=SCENE_GUARD[row])
            if row in MEMBER:
                cfg.update(member=MEMBER[row],member_draw=membership.DRAW,member_channel=membership.CHANNEL)
            if row in RECIPROCAL:
                cfg.update(reciprocal=RECIPROCAL[row],pair_seed=analytic_pool.START,pair_tasks=reciprocal.GROUPS)
            episodes=reference_open.OpenEpisodes(mode,source,steps,clean_fifths=fifths,exposure=EXPOSURE[row],track=track,
                                                relative_weights=RELATIVE.get(row),wave=WAVE.get(row),member=MEMBER.get(row),
                                                scene_guard=SCENE_GUARD.get(row),pairs=RECIPROCAL.get(row),
                                                empirical_plan=EMPIRICAL.get(row),pairing_plan=PAIRED_RADIOS.get(row),native_plan=NATIVE_REJECTION.get(row),
                                                support_plan=MIXED_TRAINING.get(row),
                                                combination=[0,1] if row in EXCHANGE else COMBINED.get(row),
                                                role_plan=EXCHANGE.get(row),soft_teacher=soft_teacher,screen=screen,
                                                rank_plan=rank_plan,rank_teacher=rank_teacher,switch_plan=switch_plan,many_plan=many_plan,repeat_plan=repeat_plan,h_plan=h_plan,twenty_plan=twenty_plan,stage_plan=stage_plan,noise=noise,fine_plan=fine_plan,keep_plan=keep_plan,
                                                geometry=parent_geometry.Teacher(reader,GEOMETRY[row]) if row in GEOMETRY else None,
                                                native_tau=threshold(array(clean).reshape(15,6,70,160))
                                                if row in EMPIRICAL or row in COMBINED or row in EXCHANGE else None)
        else:
            episodes=reference_open.OpenEpisodes(mode,source,steps)
    elif mode in field_teacher.ROWS:
        cfg.update(field_weight=field_teacher.WEIGHTS[mode],extension_scale=boundary.SLOPE,
                   extension_weight=.005,repel_weight=.015,real_seed=boundary.RADIO_SEED,
                   virtual_seed=protection.REFERENCE_SEED,virtual_episodes=steps)
        episodes=field_teacher.FieldEpisodes(mode,source,steps)
    elif row in clean_geometry.ROWS:
        cfg.update(imitation_weights=clean_geometry.WEIGHTS[row],extension_scale=boundary.SLOPE,
                   extension_weight=.005,repel_weight=.015,real_seed=boundary.RADIO_SEED,
                   virtual_seed=protection.REFERENCE_SEED,virtual_episodes=0 if row=='treal' else steps)
        episodes=clean_geometry.CleanEpisodes(row,source,reader,native_features,clean)
    elif row in protection.ROWS:
        w=protection.WEIGHTS[row]
        cfg.update(protection_weights=w,extension_scale=boundary.SLOPE,extension_weight=.005,repel_weight=.015,
                   virtual_weight=w[0],virtual_episodes=steps,real_seed=boundary.RADIO_SEED,
                   reference_seed=protection.REFERENCE_SEED,margin=protection.MARGIN)
        episodes=protection.ProtectedEpisodes(row,source,reader,native_features)
    elif mode in boundary.ROWS:
        w=boundary.WEIGHTS[mode]
        cfg.update(boundary_weights=w,extension_scale=boundary.SLOPE,extension_weight=w[0],
                   virtual_weight=w[2],virtual_episodes=steps if any(w[2:]) else 0,real_seed=boundary.RADIO_SEED)
        episodes=boundary.BoundaryEpisodes(mode,source,steps)
    elif row in ENERGY_ROWS:
        episodes=DifferenceEpisodes({'efree':'dfree','eflip':'dcrossflip'}.get(row,'dcross'))
    elif row in DELTA_ROWS:
        episodes=DifferenceEpisodes(row)
    else:
        episodes=Episodes('vshuffle' if row.endswith('shuffle') else 'vblend') if row in VIRTUAL else None
    if row in LONG_PLAN and episodes is not None:
        if mode in reference_open.ROWS:
            e=episodes.base
        else:
            e=episodes
        require(len(e.plan)==steps and (not hasattr(e,'base') or len(e.base.plan)==steps),
                'Short source or virtual schedule for E75')
    # The original installed() wraps our labeled objective with the unchanged REPL U guard.
    holder={}
    stats=[]
    from experiments.cvs_phase1_overlay.model import native_modules
    native=native_modules()
    print('TRAINER_PATH',row,native.__file__,flush=True)
    detach=native._detach_log_mapping
    def monitor(values):
        result=detach(values)
        if 'train/loss' in result:
            model=holder['model']
            require(model._cd_calls>0 and model._cd_U_seen>0 and
                    holder['objective'].calls==model._cd_calls and
                    (method(row)=='repl' or len(stats)==model._cd_calls),'Missing actual REPL or L extension')
            if model._cd_calls==1 or model._cd_calls%111==0 or model._cd_calls==667:
                print('REPL_UPDATE',row,model._cd_calls,model._cd_U_seen,model._cd_U_accepted,len(stats),flush=True)
        return result
    native._detach_log_mapping=monitor
    try:
        with extension(mode,reference,tau,stats,episodes),installed(cfg,holder,True):
            f_train.train(cfg)
    finally:
        native._detach_log_mapping=detach
    state=holder['objective'].state_dict()
    require(state['calls']==steps and state['seen']==56700*epochs and state['student_views']==6*state['seen']
            and not state['EMA_updates'] and not state['U_truth_read'],'Incomplete REPL update')
    require(len(stats)==(0 if method(row)=='repl' else steps),'Missing ground auxiliary updates')
    folder=out/'source'
    write(folder/'repl_state.json',state)
    if mode in reference_open.ALL_GUARDS:
        columns=field_teacher.COLUMNS[:-1]+['outside_hinge','known_hinge','eligible','intrusion','weighted_loss']
        if row in EXPOSURE:
            columns[-1:-1]=outsiders.COLUMNS
            if row in RELATIVE:
                columns[-1:-1]=relative.COLUMNS
            if row in WAVE:
                columns[-1:-1]=analytic_pool.COLUMNS
                write(folder/'analytic_exposure.json',episodes.analytic.info)
            if row in MEMBER:
                columns[-1:-1]=membership.COLUMNS
            if row in SCENE_GUARD:
                columns[-1:-1]=membership.GUARD_COLUMNS
            if row in EXCHANGE:
                columns[-1:-1]=brepel_pown.COLUMNS
                if row in profile_screen.ALL:
                    columns[-1:-1]=profile_screen.COLUMNS
                columns[-1:-1]=counterfactual.COLUMNS
                if row in conditional_rank.PLANS:
                    columns[-1:-1]=conditional_rank.COLUMNS
                if row in matched_switch.PLANS:
                    columns[-1:-1]=matched_switch.COLUMNS
                if row in many_radio.PLANS:
                    columns[-1:-1]=many_radio.COLUMNS
                if row in stage_harmonic.PLANS or row in blind_residual.PLANS:
                    columns[-1:-1]=stage_harmonic.COLUMNS
                if row in twenty_ground.PLANS or row in keep_correct.PLANS:
                    columns[-1:-1]=twenty_ground.COLUMNS
                if row in keep_correct.PLANS:
                    columns[-1:-1]=keep_correct.COLUMNS
                if row in harmonic_open.PLANS or row in fine_identity.PLANS:
                    columns[-1:-1]=harmonic_open.COLUMNS
                    history=episodes.h.history
                    require(len(history)==25*int(episodes.h.branch),'Wrong count of branch calibrations')
                    episodes.outsiders.info.update(h_branch_thresholds=history,h_calibration_reads=6300*len(history))
                if row in fine_identity.PLANS:
                    columns[-1:-1]=fine_identity.COLUMNS
                mask_count=int(episodes.base.base.mask.sum())
                episodes.outsiders.info.update(combination=[0,1],native_extra_support=30*mask_count,
                    clean_role_support=30*(steps-mask_count) if EXCHANGE[row][1] else 0,
                    soft_teacher_inputs=10800 if EXCHANGE[row][2] else 0,
                    soft_teacher_visits=48*steps if EXCHANGE[row][2] else 0,
                    exchange_galleries=24*steps if EXCHANGE[row][1] else 0)
            if row in COMBINED:
                columns[-1:-1]=brepel_pown.COLUMNS
                episodes.outsiders.info.update(combination=COMBINED[row],
                    native_extra_support=30*int(episodes.base.base.mask.sum()) if COMBINED[row][1] else 0)
            if row in EMPIRICAL:
                columns[-1:-1]=empirical.COLUMNS
            if row in NATIVE_REJECTION:
                columns[-1:-1]=native_rejection.COLUMNS
                if row in MIXED_TRAINING:
                    columns[-1:-1]=native_rejection.CHANNEL_COLUMNS
                if row in GEOMETRY:
                    columns[-1:-1]=parent_geometry.COLUMNS
            if row in RECIPROCAL:
                columns[-1:-1]=reciprocal.COLUMNS
                write(folder/'pair_exposure.json',episodes.paired_bank.info)
            info=episodes.outsiders.info if episodes.outsiders is not None else dict(count=0,profiles=0,
                    exposures=0,unique_recipes=0,active_profiles=0,steps=steps)
            if row in TRACKED:
                require(len(episodes.history)==(25 if cfg['track_l_threshold'] else 0),'Missing L threshold refresh')
                info.update(l_thresholds=episodes.history,calibration_reads=max(0,len(episodes.history)-1)*6300)
            write(folder/'negative_exposure.json',dict(**info,clean_support_steps=int(episodes.base.base.mask.sum()),
                  real_aux=48*steps,virtual_sibling_unknown=6*steps,main_L=128*steps,main_U=state['seen']))
        log=torch.stack(stats).reshape(epochs,222,len(columns)).mean(1).tolist()
        write(folder/'auxiliary.json',dict(columns=columns,real=True,virtual=True,epochs=log))
    elif mode in field_teacher.ROWS or mode in reference_open.ROWS:
        log=torch.stack(stats).reshape(epochs,222,len(field_teacher.COLUMNS)).mean(1).tolist()
        write(folder/'auxiliary.json',dict(columns=field_teacher.COLUMNS,real=True,virtual=mode!='rbare',epochs=log))
    elif row in clean_geometry.ROWS:
        log=torch.stack(stats).reshape(epochs,222,len(clean_geometry.COLUMNS)).mean(1).tolist()
        write(folder/'auxiliary.json',dict(columns=clean_geometry.COLUMNS,real=True,
              virtual=row!='treal',epochs=log))
    elif row in protection.ROWS:
        log=torch.stack(stats).reshape(epochs,222,len(protection.COLUMNS)).mean(1).tolist()
        write(folder/'auxiliary.json',dict(columns=protection.COLUMNS,real=True,virtual=True,epochs=log))
    elif mode in boundary.ROWS:
        log=torch.stack(stats).reshape(epochs,222,len(boundary.COLUMNS)).mean(1).tolist()
        write(folder/'auxiliary.json',dict(columns=boundary.COLUMNS,real=True,
              virtual=any(boundary.WEIGHTS[mode][2:]),epochs=log))
    elif row in ENERGY_ROWS:
        log=torch.stack(stats).reshape(epochs,222,5).mean(1).tolist()
        write(folder/'auxiliary.json',dict(columns=['drift_sq','separation_sq','cosine','energy_objective',
              'weighted_loss'],real=False,virtual=True,epochs=log))
    elif row in DELTA_ROWS:
        log=torch.stack(stats).reshape(epochs,222,6).mean(1).tolist()
        write(folder/'auxiliary.json',dict(columns=['support_norm','query_norm','cosine','positive',
              'direction_loss','weighted_loss'],real=False,virtual=True,epochs=log))
    elif stats:
        log=torch.stack(stats).reshape(epochs,222,13).mean(1).tolist()
        write(folder/'auxiliary.json',dict(columns=['as_g','as_b','as_unique','as_pull','as_repel',
            'virtual_g','virtual_b','virtual_u','known_rank','sibling_rank','wrong','outside','weighted_loss'],
            real=mode in REAL,virtual=row in VIRTUAL,epochs=log))
    done=read(folder/'complete.json')
    require(done['status']=='SOURCE_FROZEN' and done['ancestors']==[str(parent)] and
            done['updates']==steps and not done['U_truth_read'] and not done['target_access'] and
            done['head_fit_updates']==0,'Bad freeze')
    payload=torch.load(folder/'final_ssdg.pth',map_location='cpu',weights_only=False)
    require(payload['run_id']==out.parent.name and payload['candidate_id']==row and
            payload['args']['baseline_ckpt']==str(parent/'final_ssdg.pth') and
            payload['args']['lr']==LR and payload['epoch']==epochs,'Wrong frozen checkpoint')
    model=holder['model']
    model.load_state_dict(payload['model'],strict=True)
    structure=assert_structure(model,cfg)
    require(structure['order']==ORDER and structure['parameters']==232993,'Unexpected six-class model')
    return payload['model'],state


def run(row):
    require(row in ROW_SEEDS,'Unknown E50 tail')
    mode=method(row)
    epochs=duration(row)
    steps=222*epochs
    root=Path.cwd()
    project=root.parents[1]
    out=project/'runs'/root.name.removesuffix('-release')/row
    out.mkdir()
    started=perf_counter()
    rt,contract,files=ground_context(project)
    seed=ROW_SEEDS[row]
    parent=project/'runs'/SOURCE_RUN/'F'/parent_name(row)/'source'
    rt['PAMF_sources']={str(seed):str(parent)}
    reader=frozen(rt,contract,'cuda:0',seed=seed,training_runtime=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    x,order,rx,day=source_rows(files,contract,'L_s')
    samples=x[order.ravel()]
    mixing=mode in reference_open.ROWS
    if mixing:
        z,other,original_logits=reference_open.extract(reader,samples,mode,check=True)
    else:
        z,original_logits=native_features(reader,samples)
    bank=centers(z)
    initial=threshold(array(z).reshape(15,6,70,160))
    training_tau=threshold(array(other).reshape(15,6,70,160)) if mixing else initial
    soft_teacher=None
    if row in EXCHANGE and EXCHANGE[row][2]:
        from experiments.pamf_repl_view_shuffle.source import load_reader
        teacher_reader,_=load_reader(str(parent),contract,'cuda:0')
        soft_teacher=counterfactual.load_teacher(teacher_reader,project,parent,contract,seed)
        with torch.no_grad():
            probe=soft_teacher.features(torch.utils.dlpack.from_dlpack(np.ascontiguousarray(samples[:6])).cuda())
            require(probe.shape==(6,160) and bool(torch.isfinite(probe).all()),'Invalid pOwn54 teacher')
        print('SOURCE_TEACHER_PASS',row,counterfactual.TEACHER,flush=True)
    rank_teacher=None
    if row in conditional_rank.PLANS and conditional_rank.PLANS[row][1]:
        with torch.random.fork_rng(devices=[0]):
            rank_reader,_=load_reader(str(parent),contract,'cuda:0')
            rank_teacher=conditional_rank.load_teacher(rank_reader,project,parent,contract,seed)
            with torch.no_grad():
                probe=rank_teacher[0].features(torch.utils.dlpack.from_dlpack(np.ascontiguousarray(samples[:6])).cuda())
                require(probe.shape==(6,160) and bool(torch.isfinite(probe).all()),'Invalid brepel teacher')
        print('SOURCE_RANK_PASS',row,conditional_rank.BREPEL,flush=True)
    print('CHECKPOINT_SMOKE_PASS',row,os.getpid(),initial,flush=True)
    noise=blind_residual.Noise(files,contract,reader,blind_residual.PLANS[row][0]) if row in blind_residual.PLANS else None
    weights,state=fit(out,row,parent,bank,training_tau,(x,order,rx,day,contract['role_ids']['L_s']),reader,z,soft_teacher,rank_teacher,noise)
    # No synthetic evaluation radio was available during training.
    held=synthesize(HELD,'blend',True).reshape(-1,2,256)
    if method(row)=='repl':
        parent_z,_=native_features(reader,held)
        with (out/'virtual_parent.npy').open('xb') as f:
            np.save(f,array(parent_z).reshape(6,N,11,160))
    fresh={}
    clean_iq={}
    if row in EXTRA_ROWS or row in LONG_PLAN:
        for sd in FRESH:
            if row in PAIRED_ROWS or row in LONG_PLAN:
                x1,x0=synthesize(sd,'blend',True,return_clean=True)
                iq=x1.reshape(-1,2,256)
                clean_iq[sd]=x0.reshape(-1,2,256)
                if row=='tpair' or (row in REPEAT and mode=='repl'):
                    save_fresh(out,reader,clean_iq[sd],sd,'clean_parent')
            else:
                iq=synthesize(sd,'blend',True).reshape(-1,2,256)
            fresh[sd]=iq
            if row=='eratio' or (row in REPEAT and mode=='repl'):
                save_fresh(out,reader,iq,sd,'parent')
    prefix='id_backbone.encoder.'
    student={k[len(prefix):]:v for k,v in weights.items() if k.startswith(prefix)}
    head='core.id_backbone.cls_head.weight'
    changed=float((student[head]-reader.state_dict()[head].cpu()).norm())
    require(changed>0.,'Default head did not update')
    reader.load_state_dict(student,strict=True)
    reader.eval().requires_grad_(False)
    thresholds={}
    if mixing:
        z,other,logits=reference_open.extract(reader,samples,mode,check=True)
        thresholds['open']=threshold(array(other).reshape(15,6,70,160))
    else:
        z,logits=native_features(reader,samples)
    thresholds['native']=threshold(array(z).reshape(15,6,70,160))
    write(out/'freeze.json',dict(row=row,seed=seed,base=SOURCE_RUN,source=SOURCE_RUN,trained=list(range(6)),
        held=[],parent_source=str(parent),params=232993,base_epochs=50,base_steps=11100,epoch=50+epochs,
        updates=11100+steps,extra_steps=steps,head_change=changed,initial_tau=initial,training_tau=training_tau,thresholds=thresholds,
        training_seconds=perf_counter()-started,L_logit_change=float((logits-original_logits).abs().max()),
        target_reads=0,U_truth_read=False,seen=state['seen'],accepted=state['accepted']))
    print('FROZEN',row,round(perf_counter()-started,1),flush=True)
    if mixing:
        reference_open.write_pair(out,mode,reader,held,'unseen')
        for sd,iq in fresh.items():
            reference_open.write_pair(out,mode,reader,iq,f'student_{sd}')
            reference_open.write_pair(out,mode,reader,clean_iq[sd],f'clean_student_{sd}')
        if row in RELATIVE or row in NEGATIVE_REPEAT:
            from .gallery_audit import radios
            generated=radios(*source_rows(files,contract,'V'),contract['role_ids']['V'])
            _,rep,_=reference_open.extract(reader,generated,mode)
            with (out/'gallery_proxy.npy').open('xb') as f:
                np.save(f,array(rep).reshape(7,15,15,6,6,160))
            print('GALLERY_PRED',row,len(rep),flush=True)
            if row in MEMBER:
                probes=membership.validation(source_rows(files,contract,'V'),contract['role_ids']['V'])
                native,rep,_=reference_open.extract(reader,probes,mode)
                if row in EMPIRICAL or row in COMBINED or row in EXCHANGE:
                    with (out/'native_member_proxy.npy').open('xb') as f:
                        np.save(f,array(native).reshape(7,15,15,6,6,160))
                with (out/'member_proxy.npy').open('xb') as f:
                    np.save(f,array(rep).reshape(7,15,15,6,6,160))
                print('MEMBER_PRED',row,len(rep),flush=True)
        predict(row,out,reader,contract,files,project,started)
        return
    virtual_z,_=native_features(reader,held)
    with (out/'virtual_unseen.npy').open('xb') as f:
        np.save(f,array(virtual_z).reshape(6,N,11,160))
    for sd,iq in fresh.items():
        save_fresh(out,reader,iq,sd,'student')
        if row in PAIRED_ROWS or row in LONG_PLAN:
            save_fresh(out,reader,clean_iq[sd],sd,'clean_student')
    predict(row,out,reader,contract,files,project,started)


def save_fresh(out,reader,iq,seed,model):
    z,_=native_features(reader,iq)
    with (out/f'virtual_{model}_{seed}.npy').open('xb') as f:
        np.save(f,array(z).reshape(6,N,11,160))


def config(project,out,row,action):
    path=project/'runs'/SOURCE_RUN/'configs'/(action+'__'+parent_name(row)+'.json')
    c=read(path)
    require(c['run_id']==SOURCE_RUN and c['row_id']==parent_name(row) and c['model_seed']==ROW_SEEDS[row] and
            c['view_comparison']['view_count']==3 and c['readouts']==['raw'] and
            tuple(c['classes'])==OLD and set(c['tests'])=={'cross_rx','cross_both'},
            'Original target matrix required')
    c.update(run_id=out.parent.name,row_id=row)
    if action=='score':
        c.update(prediction_output=str(out/'predictions'),output_root=str(out/'scores'))
    else:
        require(action=='predict','Unknown evaluation action')
        c.update(source_output=str(out/'source'),output_root=str(out/'predictions'))
    return c


@torch.no_grad()
def predict(row,out,reader,contract,files,project,started):
    from experiments.cric_dura_comparison.evaluation import handle,reject_truth
    v,order,rx,day=source_rows(files,contract,'V')
    views=[]
    for scene in SCENES:
        ids=order[:,:,:300 if scene=='clean' else 20].ravel()
        iq=v[ids] if scene=='clean' else simulate(v,ids,rx,day,contract['role_ids']['V'],scene)
        features={}
        if method(row) in reference_open.ROWS:
            z,other,logits=reference_open.extract(reader,iq,method(row),check=True)
            features['open']=array(other)
        else:
            z,logits=native_features(reader,iq)
        with (out/(scene+'.npz')).open('xb') as f:
            np.savez(f,ids=np.asarray(contract['role_ids']['V'])[ids],native=array(z),pred=array(logits.argmax(1)),**features)
        views.append([scene,len(ids)])
        print('SOURCE_PRED',row,scene,len(ids),flush=True)
    c=config(project,out,row,'predict')
    reject_truth(c)
    require(read(c['source_contract'])==contract,'Mismatch in original prediction contract')
    dest=out/'predictions'
    dest.mkdir()
    counts={}
    for task,count in (('cross_rx',126000),('cross_both',42000)):
        root=c['tests'][task]['views_root']
        m,ids,pos=handle(root,c['classes'])
        require(len(ids)==count,'Wrong target population')
        values={}
        for scene in SCENES:
            path=m['clean_ref'] if scene=='clean' else Path(m.get('observations_root',root))/(scene+'.npy')
            iq=np.load(path,mmap_mode='r',allow_pickle=False)
            require(iq.ndim==3 and iq.shape[1:]==(2,256),'Wrong target observations')
            pred=[]
            from .worker import tensor
            for start in range(0,len(ids),128):
                ix=pos[start:start+128] if pos is not None else slice(start,start+128)
                x=tensor(np.ascontiguousarray(iq[ix],dtype=np.float32))
                logits=reader.classify_features(reader.features(x))
                require(logits.shape==(len(x),6) and bool(torch.isfinite(logits).all()),'Invalid default logits')
                pred.append(array(logits.argmax(1)))
            values['raw__'+scene]=np.concatenate(pred)
            print('FROZEN_PREDICTION',row,task,scene,count,round(perf_counter()-started,1),flush=True)
        (dest/task).mkdir()
        np.savez(dest/task/'predictions.npz',ids=ids,**values)
        counts[task]=dict(count=count,views=list(SCENES),readouts=['raw'])
    write(dest/'complete.json',dict(status='ALL_PREDICTIONS_COMPLETE',run_id=c['run_id'],row_id=row,
          tests=counts,views=list(SCENES),readouts=['raw'],truth_read=False,query_fit=False))
    write(out/'predicted.json',dict(row=row,views=views,validation_updates=0,default_logit_max_change=0.,
          seconds=perf_counter()-started,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
          peak_mib=torch.cuda.max_memory_reserved()/2**20))


def score(row):
    from .score import run as score_source
    root=Path.cwd()
    project=root.parents[1]
    out=project/'runs'/root.name.removesuffix('-release')/row
    freeze=read(out/'freeze.json')
    require(row in ROW_SEEDS and freeze['row']==row and freeze['seed']==ROW_SEEDS[row] and freeze['epoch']==50+duration(row) and
            freeze['updates']==11100+222*duration(row) and freeze['base']==SOURCE_RUN and
            len(read(out/'predicted.json')['views'])==7,'Incomplete frozen outputs')
    rt,_,_=ground_context(project)
    import experiments
    experiments.__path__.append(str(Path(rt['phase1_release'])/'experiments'))
    from experiments.pamf_repl_view_shuffle.evaluation import score as score_targets
    score_targets(config(project,out,row,'score'))
    require(read(out/'scores/complete.json')['status']=='SCORED_COMPLETE','Missing independent target score')
    held=np.load(out/'virtual_unseen.npy',allow_pickle=False)
    diagnostic=dict(seed=HELD,student=score_features(held,freeze['thresholds']['native']))
    if method(row)=='repl':
        parent=np.load(out/'virtual_parent.npy',allow_pickle=False)
        diagnostic['parent']=score_features(parent,freeze['initial_tau'])
    if row in EXTRA_ROWS or row in LONG_PLAN:
        diagnostic['fresh']={}
        for sd in FRESH:
            group={}
            for model in (['student','parent'] if row=='eratio' or (row in REPEAT and method(row)=='repl') else ['student']):
                z=np.load(out/f'virtual_{model}_{sd}.npy',allow_pickle=False)
                tau=freeze['thresholds']['native'] if model=='student' else freeze['initial_tau']
                group[model]=score_features(z,tau,sd)
            if row in PAIRED_ROWS or row in LONG_PLAN:
                for model in (['clean_student','clean_parent'] if row=='tpair' or (row in REPEAT and method(row)=='repl') else ['clean_student']):
                    z=np.load(out/f'virtual_{model}_{sd}.npy',allow_pickle=False)
                    tau=freeze['initial_tau'] if model=='clean_parent' else freeze['thresholds']['native']
                    group[model]=score_features(z,tau,sd)
            diagnostic['fresh'][str(sd)]=group
    if method(row) in reference_open.ROWS:
        diagnostic['open']=reference_open.score_pair(out,freeze)
    write(out/'virtual_scores.json',diagnostic)
    if row in RELATIVE or row in NEGATIVE_REPEAT:
        from .gallery_audit import score_one
        _,contract,files=ground_context(project)
        _,order,_,_=source_rows(files,contract,'V')
        physical=np.asarray(contract['role_ids']['V'])[order[:,:,:20]]
        radios=np.load(out/'gallery_proxy.npy',allow_pickle=False)
        results=score_one(row,out,'open',radios,freeze['thresholds']['open'],physical)
        write(out/'gallery_scores.json',dict(row=row,results=results))
        if row in MEMBER:
            write(out/'member_scores.json',membership.score(row,out,physical,freeze['thresholds']['open']))
            if row in EMPIRICAL or row in COMBINED or row in EXCHANGE:
                write(out/'native_member_scores.json',membership.score(
                    row,out,physical,freeze['thresholds']['native'],field='native',
                    path=out/'native_member_proxy.npy'))
    score_source(row)


if __name__=='__main__':
    (score if len(sys.argv)>2 and sys.argv[2]=='score' else run)(sys.argv[1])
