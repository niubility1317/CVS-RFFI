"""Attribute existing Practical repairs to distinct frozen native stages."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.pamf_lora_main import unified_fixed_stage_tail_expanded as expanded
from experiments.pamf_lora_main import unified_phase_cycle_source as phase
from experiments.pamf_lora_main import unified_stage_tail_cascade_source as cascade


SIDES = ('lora', 'wisig')
VIEWS = phase.stage.VIEWS
PHASE_CODE = 'c2a555b992e757832686b52637f2b07ac6ed6865'
CASCADE_CODE = '1dcc24babd5fe9a9c1f0b2dd46c5805a32294e7a'
EXPANDED_CODE = '3b2a31fb77b18c809e8f8ad9aa929452e75597eb'
REFERENCES = ('full', 'half_strength_merge')
SMALL_ROUTES = {
    'frozen_halves': ('half_strength_merge', 'coarse_only', 'refinement_only'),
    'cascade_components': ('half_strength_merge', 'conditional_stage', 'packet_detail_gate', 'stage_tail_cascade'),
    'phase_controls': ('phase_consensus', 'matched_nominal'),
    'grouped_weight_updates': ('agreement_group_merge', 'pooled_stage_merge'),
}
LARGE_ROUTES = {
    'stage_phase_terms': ('half_strength_merge', 'reference_phase_half'),
    'stage_and_tail': ('half_strength_merge', 'reference_phase_half', 'fixed_full_stage_tail', 'reference_phase_half_tail'),
    'separate_tail_proposals': ('packet_detail_gate', 'dual_amplitude_proposal'),
}


def terminal(root, status):
    state = phase.read(root/'state.json')
    if state['status'] != f'{status}_SCORED' or state['truth_last'] is not True or state['target_reads'] != 0:
        raise ValueError(f'Expected completed independent source panel {root.name}')


def picked(decisions, names, selected):
    return {name: decisions[:, names.index(name)] for name in selected}


def panels(project):
    runs = project/'runs'
    folded_root, cascade_root, expanded_root = (runs/method.RUN for method in (phase, cascade, expanded))
    for root, module in ((folded_root, phase), (cascade_root, cascade), (expanded_root, expanded)):
        terminal(root, module.STATUS)
    loaded = {}
    for side in SIDES:
        current = phase.frozen(folded_root, side, PHASE_CODE)
        stages = cascade.frozen(cascade_root, side, CASCADE_CODE)
        large_ids, large_rx, large_days, large_pred = expanded.frozen(project, expanded_root, side, EXPANDED_CODE)
        if not all(np.array_equal(x, y) for x, y in zip(current[:3], stages[:3], strict=True)):
            raise ValueError('Small source panels use different physical rows')
        for name in REFERENCES:
            if not np.array_equal(current[3][:, phase.MODES.index(name)], stages[3][:, cascade.MODES.index(name)]):
                raise ValueError(f'Small source panels differ at {name}')
        if np.intersect1d(current[0], large_ids).size:
            raise ValueError('Small and expanded source panels must use disjoint physical packets')
        arms = picked(current[3], phase.MODES, (*REFERENCES, 'coarse_only', 'refinement_only',
            *SMALL_ROUTES['grouped_weight_updates'], *SMALL_ROUTES['phase_controls']))
        arms.update(picked(stages[3], cascade.MODES, SMALL_ROUTES['cascade_components'][1:]))
        selected = ('full', *dict.fromkeys(name for family in LARGE_ROUTES.values() for name in family))
        loaded[side] = (*current[:3], arms), (large_ids, large_rx, large_days, picked(large_pred, expanded.MODES, selected))
    return loaded


def summarize(correct, reference, families):
    anchor = correct[reference]
    misses = ~anchor
    changes = {}
    for name, hit in correct.items():
        repairs, harms = int((misses & hit).sum()), int((anchor & ~hit).sum())
        changes[name] = dict(repaired=repairs, harmed=harms, net=repairs-harms)
    coverage = {}
    for label, names in families.items():
        alternatives = np.stack([correct[name] for name in names])
        correct_count = alternatives.sum(0)
        coverage[label] = dict(
            repair_ceiling=int((misses & (correct_count > 0)).sum()),
            all_wrong=int((misses & (correct_count == 0)).sum()),
            exposed_to_harm=int((anchor & (correct_count < len(names))).sum()),
            unique_repairs={name: int((misses & hit & (correct_count == 1)).sum())
                            for name, hit in zip(names, alternatives, strict=True)},
        )
    return dict(observations=anchor.size, reference_correct=int(anchor.sum()), reference_wrong=int(misses.sum()),
                readouts=changes, coverage=coverage)


def source_report(payload, truth, families, reference):
    _, receivers, _, predictions = payload
    correct = {name: values == truth[None] for name, values in predictions.items()}
    families = {**families, 'combined': tuple(name for name in correct if name != reference)}

    def region(scenes, rows=slice(None)):
        return summarize({name: hit[scenes, rows] for name, hit in correct.items()}, reference, families)

    return dict(
        clean=region(0), six_scene=region(slice(1, None)), low_urban=region(-1),
        per_receiver={str(code): dict(six_scene=region(slice(1, None), receivers == code),
                                      low_urban=region(-1, receivers == code)) for code in np.unique(receivers)},
        per_transmitter={str(code): dict(six_scene=region(slice(1, None), truth == code),
                                         low_urban=region(-1, truth == code)) for code in np.unique(truth)},
    )


def analyze(project):
    registered = panels(project)
    results = {}
    for side, (small, large) in registered.items():
        reports = {}
        for label, payload, families in (('small', small, SMALL_ROUTES), ('expanded', large, LARGE_ROUTES)):
            ids, rx, _, _ = payload
            truth = phase.lag.parent.gain.validation.source_truth(project, side, ids, rx)
            reports[label] = dict(physical_packets=len(ids), versus_full=source_report(payload, truth, families, 'full'))
            if label == 'small':
                other_families = {**families, 'cascade_components': ('full', *families['cascade_components'][:-1])}
                reports[label]['versus_cascade'] = source_report(payload, truth, other_families, 'stage_tail_cascade')
        results[side] = reports
    return dict(status='SOURCE_REPAIR_ATTRIBUTION_VERIFIED', truth_last=True, target_reads=0,
                training_steps=0, panels=[phase.RUN, cascade.RUN, expanded.RUN], views=list(VIEWS), results=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.project), separators=(',', ':')))
