import json
from pathlib import Path
import subprocess
import sys

root = Path.cwd()
art = Path(__file__).resolve().parent
sys.path.insert(0, 'project:/tools')
from experiment_registry import register

parent = '20261126-phase1-lora-w24-first-direction-s2026112991-r01'
run = art.name
spec = json.loads((root / 'automation_reports' / 'CV-SincNet' / parent / 'experiment.json').read_text(encoding='utf-8'))
spec.pop('registered_at', None)
spec.update(run_id=run, display_name='LoRa W24 实收增益联合训练',
            description='匹配训练检验实收噪声驱动的中心修正强度，固定 Full 七景。')
spec['parent_run_ids'].append(parent)
spec['parent_run_ids'].append('20261126-phase1-lora-w24-observed-dose-s2026092702-r01')
spec['code']['commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
spec['data']['leo_config_ref'] = 'Registered native Full practical views only.'
spec['checkpoint']['selection_rule'] = (
    'Freeze both at step 3600. On identical 300 Full source V packets, adaptive effective half must beat '
    'direct, matched fixed readout, and original 40k all-half on the six-scene count, meet all three on '
    'low urban, and meet direct on clean. Only then dispatch three Full formal shards of 10,000 packets each.')
execution = spec['execution']
for key in ('remote_run_root', 'remote_log_root', 'local_artifact_root', 'launch_command'):
    execution[key] = execution[key].replace(parent, run).replace('--direction', '--readout')
execution['gpu_policy'] = ('Physical GPU pool 0, 3, 7 in enumerated order, one worker per GPU for this run, '
                           'two total, at least 12 GiB free, fewer than eight compute processes per card; preserve other owners.')
spec['metrics_plan']['prediction_ref'] = spec['metrics_plan']['prediction_ref'].replace(parent, run)
spec['metrics_plan']['scorer_ref'] = spec['metrics_plan']['scorer_ref'].replace('--direction', '--readout')
spec['expected_artifacts'] = [item.replace('direction_control', 'readout_control')
                             .replace('direction_first', 'readout_adaptive').replace('w24_direction_', 'w24_readout_')
                             for item in spec['expected_artifacts']]
spec['notes'] = [
    'Both arms use identical 20,000 U_s fit packets, 500 held U_s, random initialization, generic perturbation '
    'stream and AdamW schedule at 3,600 batch-16 updates. They retain two learned priors and four CG steps.',
    'Only the effective final endpoint varies. With native, receive-only off-band noise variance q '
    'aggregated by chirp power, define g = 0.5 + q/(q + 0.275^2). The adaptive endpoint is y + 2*g*(z-y) '
    'and actual deployed writeback uses half that endpoint edit. The auxiliary full-final and full diagnostic '
    'also use the scaled endpoint. The fixed arm uses z and delivers half of its unscaled edit.',
    'Pre-solve coarse output, first MAP, native edges, F parameters, head, preprocessing, class map and '
    'inference rules remain fixed by the original recipe and archived bindings. Raw clean pairs are used '
    'only for source IQ training loss. No simulator trace, source TX, W24 weights/outputs, V or target during fit.',
    'The user requested Full only. Formal targets are 162000/180000 practical, 25500/30000 low urban, 28566/30000 clean.',
]
for row, old, name, method in zip(spec['rows'], ('direction_control', 'direction_first'),
                                  ('readout_control', 'readout_adaptive'),
                                  ('Fixed half readout', 'Receive-conditioned adaptive writeback in training'), strict=True):
    for key, val in row.items():
        if isinstance(val, str):
            row[key] = val.replace(parent, run).replace(old, name)
    row['method'] = method
    row['expected_artifacts'] = [item.replace(old, name) for item in row['expected_artifacts']]

(art / 'source-context.json').write_bytes((art.parent / parent / 'source-context.json').read_bytes())
spec_path = art / 'experiment_spec.json'
with spec_path.open('x', encoding='utf-8', newline='\n') as output:
    output.write(json.dumps(spec, ensure_ascii=False, indent=2) + '\n')
folder = register(root, spec_path)
with (folder / 'report.md').open('a', encoding='utf-8', newline='\n') as report:
    report.write("""
## 预登记方法与对照

固定双独立先验、四次 warm-start CG 和原生边缘。两臂从零训练，使用同一随机种子、20,000 个源 U 拟合包、500 个源 U 留出包、通用扰动和 AdamW 日程，批量 16，固定 3,600 步。实验臂将实收带外噪声估计转换成逐包增益，并接入最终中心修正。已有末级全量辅助损失同时作用于缩放后的终点。对照臂保留原训练终点和固定半量推理。源域全量消融对应各自有效终点。训练及冻结阶段读取 W24、TX、V 和目标均为零。

冻结后在同一 300 包 Full 源 V 面板上独立评分。实验臂的部署读出须在六景优于直通、匹配对照及 40,000 步原半量，低城区至少持平三者，clean 至少持平直通。达标才自动运行 30,000 包 Full 七景，对全部冻结预测作本机独立 truth-last 评分。

9 项定向测试通过。独立审查未发现 P0/P1 问题。
""")
print(folder)
