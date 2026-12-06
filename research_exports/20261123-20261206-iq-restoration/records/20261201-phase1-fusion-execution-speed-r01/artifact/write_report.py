
from datetime import datetime,timezone
import importlib.util
import json
from pathlib import Path
import statistics
import sys

p,q=json.loads(sys.stdin.readline()),json.loads(sys.stdin.readline())
tool=Path('project:/tools/experiment_registry.py')
spec=importlib.util.spec_from_file_location('experiment_registry',tool)
registry=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=registry
spec.loader.exec_module(registry)
base=Path('project:/automation_reports/CV-SincNet')
lo=json.loads((Path(p['inputs'])/'lora-fit.json').read_text())
lp=json.loads((Path(p['inputs'])/'lora-predict.json').read_text())
wi=json.loads((Path(q['inputs'])/'wisig-fit.json').read_text())
wp=json.loads((Path(q['inputs'])/'wisig-predict.json').read_text())
assert all(x['status']=='VERIFIED' for x in (lo,lp,wi,wp))
assert wp['identical_to_archived']==7*2048
assert all(x['identical_to_archived']==256 for x in lp['cases'].values())
def row(label,orig,fast):
    return f'| {label} | {orig:.2f} 秒 | {fast:.2f} 秒 | {orig/fast:.2f}× |'
text=[
 '# LoRa 与 WiSig 训练及正式预测加速',
 '',
 'N607 使用 RTX 3090、FP32，关闭 TF32。加速提交 ' + f"`{p['git']}`。",
 '',
 '## 训练',
 '',
 '| 计时范围 | 原路径 | 加速路径 | 加速比 |',
 '|---|---:|---:|---:|']
for alias,run in (('LoRa',lo),('WiSig',wi)):
    eager,graph=(run['timings'][v] for v in ('eager','graph'))
    text += [row(f'{alias} 40 步训练循环',eager['loop'],graph['loop']),
             row(f'{alias} 含源样本准备',eager['total'],graph['total'])]
text += [
 '',
 'CUDA Graph 重放前向、反传和梯度裁剪。每次检查损失、信道系数和梯度范数后执行原 AdamW 更新。两侧采用同种子、原损失和学习率，按原批次顺序各训练 40 步。LoRa 使用 200 个合法源 U 包及授权冻结 E104 同包表征，WiSig 使用 600 个合法源 U 包的两份独立模拟观察且保持 F-free。参数最大绝对差分别为 ' +
 f"{lo['max_parameter_difference']:.3g} 和 {wi['max_parameter_difference']:.3g}。同源 smoke 默认头分类一致。",
 '',
 'LoRa 峰值 CUDA 已分配 ' + f"{lo['timings']['eager']['peak_mib']:.0f}→{lo['timings']['graph']['peak_mib']:.0f} MiB，WiSig 为 {wi['timings']['eager']['peak_mib']:.0f}→{wi['timings']['graph']['peak_mib']:.0f} MiB。这里的峰值对应短程对拍。",
 '',
 '## 正式预测路径回放',
 '',
 '| 计时范围 | 原路径 | 加速路径 | 加速比 |',
 '|---|---:|---:|---:|']
for view,label in (('clean','LoRa clean 256 包'),('practical_low_urban','LoRa 低城区 256 包')):
    values=lp['cases'][view]
    text.append(row(label,statistics.median(values['eager']),statistics.median(values['pipeline'])))
p1,p3=(wp['cases'][v] for v in ('one-gpu','three-gpu'))
text += [row('WiSig 七景各 2048 包，含启动',p1['wall_seconds'],p3['wall_seconds']),
         row('WiSig 七景预测阶段，最长工作进程',p1['gpu_compute_makespan'],p3['gpu_compute_makespan']),
 '',
 'LoRa 回放采用历史相位保持模型、正式 Pluto-2 原生 Full 输入和 W24 E104 默认头。实测包括信道生成和恢复。CPU 信道渲染按物理包顺序与 GPU 推理重叠，恢复张量通过 DLPack 传给原正式特征提取。clean 和低城区共 512 条分类与归档完全一致。',
 '',
 'WiSig 使用历史相位保持模型及相同的冻结默认头，单卡 GPU7 与三卡 GPU7／1／6 都逐景输出。两路的 14,336 条分类分别与归档完全一致。正式调度可使用至多三张卡，分片全部成功且七景齐全后写入冻结状态。',
 '',
 '预测回放只使用历史已曝光 IQ 和归档盲预测，真值读取为 0。以上为共享节点实测和固定子集回放。完整测试矩阵的总耗时仍待后续正式运行测量。',
 '',
 'WiSig 第一次测速的环境缺少 R17 工具文件，在载入阶段退出。r02 补入所需 Git 文件并完成验证；LoRa r01 持续运行至完成。两组发布均核对了归档、远端编译和进程身份，原失败日志已保留。',
 '',
 f"[LoRa 训练原始结果]({p['inputs']}/lora-fit.json) · [LoRa 预测原始结果]({p['inputs']}/lora-predict.json) · [WiSig 训练原始结果]({q['inputs']}/wisig-fit.json) · [WiSig 预测原始结果]({q['inputs']}/wisig-predict.json)",
 '']
for run,dataset,train,scenes,parents in (
    (p,'lora',lo,['clean','practical_low_urban'],['20261201-phase1-lora-joint-native-gain-s2026120129-r01','20261130-phase1-lora-phase-formal-s2026115017-r01']),
    (q,'wisig',wi,list(p1['seconds']),['20261201-phase1-wisig-joint-native-gain-s2026120141-r01','20261130-phase1-wisig-phase-formal-s2026115025-r01'])):
    remote=f"{run['proj']}/runs/{run['id']}"
    source=base/parents[0]/'experiment.json'
    data=json.loads(source.read_text(encoding='utf-8'))['data']
    data.update(physical_ids_ref='Fixed source-U sampling with the existing seed; previously exposed blind formal prefix only for execution replay.')
    label='LoRa' if dataset=='lora' else 'WiSig'
    seed=2026120129 if dataset=='lora' else 2026120141
    command=f"{run['n607py']} -u {remote}/benchmark.py {dataset}"
    arts=[f'{dataset}-fit.json',f'{dataset}-predict.json',f'{dataset}.log','launch.json']
    record=dict(schema=registry.SCHEMA,run_id=run['id'],group_id='phase1-training-testing-throughput',
       display_name=f'{label} graph training and formal execution timing',description='Compare exact same-source 40-update training and the frozen formal prediction execution route.',
       kind='diagnostic',stage='Phase1',authorization='Active goal and explicit request to accelerate training and testing.',
       aliases=[],tags=['performance',label,'cuda-graph','truth-last'],parent_run_ids=parents,
       comparison_group_id=None,replaces_run_id=None if dataset=='lora' else p['id'],
       code=dict(commit=run['git'],checkout=run['w'],environment='N607 CVS-RFFI RTX 3090, FP32/TF32 off',
                 cwd=f"{run['proj']}/releases/{run['id']}-release"),data=data,
       permissions=dict(regime='legal_source_U_and_previously_exposed_blind_inference',query_use='prediction_replay_only',
                 external_method_exception=None,claim_scope='Execution time and fixed output parity; zero target truth and target fitting.'),
       checkpoint=dict(initialization='Same seed and lawful source parent as joint recovery; unchanged archived phase-preserving checkpoint for timing.',
                 sources=[dict(ref=x,role='existing immutable checkpoint evidence') for x in parents],
                 contract_check_ref=data['contract_ref'],provenance_verdict='Same-contract source initialization and archived heads, existing legal fit scopes.',
                 selection_rule='Fixed 40 steps; no target-based weight selection.'),
       execution=dict(host='N607', launch_owner='current Codex chat',
                 gpu_policy='GPU5; four CPU channel workers' if dataset=='lora' else 'GPU7; compare GPU7 and GPU7/1/6 for prediction',
                 remote_run_root=remote,remote_log_root=remote,local_artifact_root=run['inputs'],launch_command=command,
                 stop_rule='Stop on real smoke failure, nonfinite loss, state tolerance, or historical class disagreement.'),
       expected_artifacts=arts,metrics_plan=dict(metric_names=['elapsed seconds','state tolerance','class parity','peak CUDA memory'],
                 dimensions=scenes,prediction_ref=remote,scorer_ref='Archived class decisions only.'),
       rows=[dict(row_id=f'{dataset}_execution_replay',method='FP32 graph train and frozen prediction execution',purpose='candidate',
                 config_ref='preregistration.md',resolved_config_ref='benchmark.py',data_overrides=dict(target_truth_reads=0,target_fitting=False),
                 seeds=dict(model=seed,split=None,data=seed,augmentation=seed+7 if dataset=='lora' else None,support=None,evaluation=None),
                 seed_notes='Original source schedule and fixed observation prefix; no randomized target split or scoring.',scenario=scenes,
                 budget_ref='40 optimizer updates each and fixed blind formal replay',output_root=remote,log_path=f'{remote}/{dataset}.log',
                 command=command,expected_artifacts=arts)],
       notes=['See the preregistration and measured report.'],registered_at=datetime.now(timezone.utc).isoformat(timespec='seconds'))
    errors=registry.validate_spec(record,True)
    if errors:
        raise ValueError(errors)
    report=Path(run['out'])
    with (report/'experiment.json').open('w',encoding='utf-8') as stream:
        json.dump(record,stream,ensure_ascii=False,indent=2)
        stream.write('\n')
    with (report/'report.md').open('w',encoding='utf-8') as stream:
        stream.write('\n'.join(text) if dataset=='lora' else f"# WiSig 执行加速验证\n\n[两数据集完整报告]({p['out']}/report.md)。\n")
    registry.event(base.parents[1],run['id'],'ANALYZED',
       [f"{run['inputs']}/{dataset}-fit.json",f"{run['inputs']}/{dataset}-predict.json"],
       'VERIFIED paired FP32 source update and archived blind prediction replay.')
print('REPORTS_AND_REGISTRY_RECORDS_WRITTEN')
registry.build(base.parents[1],managed_only=True)
print('REGISTRY_INDEX_UPDATED')
