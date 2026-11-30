"""Collect reports from the cross-candidate truth-last scoring replacements."""
import argparse
import json
from pathlib import Path
import time

from experiments.pamf_lora_main import shared_fresh_report as report
from experiments.pamf_lora_main import shared_fresh_score_barrier as barrier


def watch_report(variant, ssh_config, local_score_root, output):
    # The barrier watcher creates its local root only after both matrices freeze,
    # and it may then take hours to copy and score LoRa predictions.
    while True:
        try:
            local = json.loads((local_score_root/'state.json').read_text(encoding='utf-8-sig'))
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(30)
            continue
        if local.get('status') == 'FAILED':
            raise RuntimeError('Independent local LoRa scoring failed')
        if local.get('status') == 'LORA_SCORED' and local.get('truth_last') is True:
            break
        time.sleep(30)
    original = report.fresh.run_id
    report.fresh.run_id = lambda variant, phase: barrier.score_run(variant) if phase == 'score' else original(variant, phase)
    try:
        report.watch(variant, ssh_config, local_score_root, output)
    finally:
        report.fresh.run_id = original


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=tuple(barrier.fresh.MODELS), required=True)
    for field in ('ssh-config', 'local-score-root', 'output'):
        parser.add_argument('--'+field, type=Path, required=True)
    watch_report(**vars(parser.parse_args()))
