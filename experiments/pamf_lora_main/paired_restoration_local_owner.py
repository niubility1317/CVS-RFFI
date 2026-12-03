"""Watch the authorized N607 run and score LoRa locally after each row freezes."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from experiments.pamf_lora_main.paired_restoration_run import METHODS, RUN
from experiments.pamf_lora_main.paired_restoration_score import compare, score


def atomic(path, payload):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def write_report(root, report):
    lines = ['# LoRa 与 WiSig 同数据集独立恢复及融合比较', '',
             '每侧使用自身源数据、冻结识别器和通用扰动分别训练。DURA 对照为从零训练的双阶段 R69，LoRa 按 256 点窗口处理。融合使用该侧新训练的三阶段 R17 和实增益分支，保护门控在通用扰动上重新校准。',
             '七景预测固定后独立评分。两个历史完整基准均已有研发曝光。', '',
             '| 数据集 | 方法 | Clean | 六景等权均值 | 低城区 |',
             '| --- | --- | ---: | ---: | ---: |']
    for side in ('lora', 'wisig'):
        for method in METHODS:
            p = root / side / (method + '-scores.json')
            row = json.loads(p.read_text(encoding='utf-8'))
            lines.append(f"| {side} | {method} | {100*row['accuracy']['clean']:.4f}% | "
                         f"{100*row['six_accuracy']:.4f}% | {100*row['accuracy']['practical_low_urban']:.4f}% |")
    lines.extend(('', '各侧融合对 DURA、R17 和实增益的同包比较见各自 paired-comparison.json。'))
    with Path(report).open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines) + '\n')


def watch(ssh_config, project, dataset_root, local_root, report):
    root = Path(local_root)
    root.mkdir(parents=True, exist_ok=True)
    lora = root / 'lora'
    wisig = root / 'wisig'
    lora.mkdir(exist_ok=True)
    wisig.mkdir(exist_ok=True)
    remote = f'{project}/runs/{RUN}'
    connection = ['-F', str(ssh_config), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10']
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    scored = set()
    read_failures = 0
    try:
        while True:
            try:
                call = subprocess.run(['ssh', *connection, '-T', 'N607', 'cat', remote + '/state.json'],
                                      capture_output=True, text=True, timeout=30, check=True)
                state = json.loads(call.stdout)
                read_failures = 0
            except (subprocess.SubprocessError, json.JSONDecodeError) as error:
                read_failures += 1
                atomic(root / 'local-state.json', dict(status='WAIT_REMOTE_STATE', scored=sorted(scored),
                    attempts=read_failures, last_error=type(error).__name__))
                if read_failures >= 20:
                    raise RuntimeError('Cannot read remote state after 20 attempts') from error
                time.sleep(30)
                continue
            if state.get('run_id') != RUN:
                raise ValueError('Remote owner state refers to a different run')
            done = set(state.get('complete', []))
            for method in METHODS:
                if method in scored or f'predict:lora:{method}' not in done:
                    continue
                folder = lora / (method + '-predictions')
                if folder.exists():
                    raise FileExistsError(f'Existing local prediction destination: {folder}')
                subprocess.run(['scp', *connection, '-r',
                                f'N607:{remote}/lora/{method}-predictions', str(folder)],
                               timeout=300, check=True)
                score(folder, 'lora', method, dataset_root, lora / (method + '-scores.json'))
                scored.add(method)
                atomic(root / 'local-state.json', dict(status='SCORING', scored=sorted(scored)))
            if state['status'] == 'FAILED':
                raise RuntimeError(f'Remote worker failed: {state.get("failures", {})}')
            if state['status'] == 'REMOTE_COMPLETE' and scored == set(METHODS):
                compare(lora, 'lora', dataset_root, lora / 'paired-comparison.json')
                for name in (*[method + '-scores.json' for method in METHODS], 'paired-comparison.json'):
                    path = wisig / name
                    if path.exists():
                        raise FileExistsError(f'Existing local scoring destination: {path}')
                    subprocess.run(['scp', *connection, f'N607:{remote}/wisig/{name}', str(path)],
                                   timeout=120, check=True)
                write_report(root, report)
                atomic(root / 'local-state.json', dict(status='ANALYZED', scored=sorted(scored),
                                                       remote_status=state['status']))
                print('PAIRED_LOCAL_OWNER_ANALYZED', flush=True)
                return
            time.sleep(30)
    except Exception as error:
        atomic(root / 'local-state.json', dict(status='FAILED', scored=sorted(scored), error=str(error)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('ssh-config', 'project', 'dataset-root', 'local-root', 'report'):
        parser.add_argument('--' + key, required=True)
    watch(**vars(parser.parse_args()))
