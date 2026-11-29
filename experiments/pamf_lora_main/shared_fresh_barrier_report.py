"""Collect reports from the cross-candidate truth-last scoring replacements."""
import argparse
from pathlib import Path

from experiments.pamf_lora_main import shared_fresh_report as report
from experiments.pamf_lora_main import shared_fresh_score_barrier as barrier


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=tuple(barrier.fresh.MODELS), required=True)
    for field in ('ssh-config', 'local-score-root', 'output'):
        parser.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    original = report.fresh.run_id
    report.fresh.run_id = lambda variant, phase: barrier.score_run(variant) if phase == 'score' else original(variant, phase)
    try:
        report.watch(**args)
    finally:
        report.fresh.run_id = original
