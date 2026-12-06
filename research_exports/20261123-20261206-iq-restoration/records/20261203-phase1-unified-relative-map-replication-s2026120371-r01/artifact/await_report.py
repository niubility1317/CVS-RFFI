
"""Render and register the current formal results when independent scoring completes."""
import json
from pathlib import Path
import subprocess
import sys
from time import sleep

root = Path(__file__).resolve().parent
with (root/'registration-spec.json').open(encoding='utf-8') as stream:
    run = json.load(stream)['run_id']
reports = Path('project:/automation_reports/CV-SincNet') / run
sys.path.insert(0, 'project:/tools')
import experiment_registry as registry

complete = root/'score'/'complete.json'
while not complete.is_file():
    sleep(55)
    failures = root/'watcher.stderr.log'
    if failures.is_file() and 'Traceback (most recent call last)' in failures.read_text(encoding='utf-8'):
        raise RuntimeError('Independent watcher needs attention. Preserve its log and artifacts.')
subprocess.run([sys.executable, '-X', 'utf8', str(root/'render_report.py')], check=True)
registry.event(Path('project:'), run, 'ANALYZED',
               [str(complete), str(reports/'report.md')],
               'VERIFIED both independent truth-last scores and same-packet seven-view analysis.')
print('FORMAL_REPORT_VERIFIED', flush=True)
