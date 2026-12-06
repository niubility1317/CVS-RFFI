import json
from pathlib import Path
import subprocess
import sys


root = Path.cwd()
shared = Path('project:')
run = '20261128-phase1-lora-raw8192-paired-denoise-first-stage-full-s2026113027-r01'
previous = '20261127-phase1-lora-raw8192-paired-denoise-full-s2026113027-r01'
reports = Path('automation_reports/CV-SincNet')
artifact = shared/'local_artifacts'/run
plan = json.loads((reports/previous/'experiment.json').read_text(encoding='utf-8').replace(previous,run))
commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
plan.update(display_name='LoRa 配对去噪第一阶段的正式 Full 消融',
            description='Both original frozen denoisers with a fixed first-stage-only readout, paired with both frozen final-stage decisions.')
plan['code']['commit'] = commit
plan['tags'][-1] = 'first-stage-ablation'
plan['parent_run_ids'].append(previous)
plan['checkpoint']['initialization'] = 'No fit. Both fixed source 20000-step denoisers exactly as used in the completed two-stage Full.'
plan['checkpoint']['selection_rule'] = 'Add both fixed first-stage readouts in the established 30k panel. No source-score or target-score selection.'
plan['execution']['gpu_policy'] = 'N607 [0,7,6,2,3], max two own workers across two cards, each at least 12 GiB actual free and <8 contexts.'
plan['execution']['launch_command'] = plan['execution']['launch_command'].replace(' publish ', ' publish --coarse ')
plan['execution']['stop_rule'] = ('Stop on bad freeze/identity, phase-one tensor mismatch in real U_s smoke, target '
                                  'contract violation, direct row parity, or incomplete prediction matrix.')
plan['notes'] = [
    'Rationale from the frozen source diagnostic before the full two-stage score: the same-action first stage removed more aligned noise and its second stage reduced recognition.',
    'Known existing formal scores are prior exposure. New comparison freezes both first-stage rows and all other settings, with no tuning, decoding rule search or target-feedback selection.',
    'Run both first stages for all seven views. Official identical physical IDs and E104 preprocessing. Existing blind two-stage predictions and older comparators form the read-only prefix.',
    'A single executable no-query smoke validates bitwise equality of first-stage-only vs the intermediate tensor in the normal two-stage pipeline before releasing target IQ.',
]
row = plan['rows'][0]
row['method'] = 'Matched first-stage-only Full: clean_mean_coarse, shared_action_coarse; read-only two-stage and baseline prefix.'
row['budget_ref'] = 'No training. 7 views x 30,000 physical packages for both first-stage paths.'
path = artifact/'registration-input.json'
with path.open('x',encoding='utf-8') as output:
    json.dump(plan,output,indent=2,ensure_ascii=False)
    output.write('\n')
sys.path.insert(0,str(shared/'tools'))
from experiment_registry import register

folder = register(root,path)
(folder/'report.md').write_text(f"""# LoRa 配对去噪第一阶段的正式 Full 消融

对两份固定 20,000 步权重执行第一阶段读出消融。直接输出原两阶段前向的中间波形，仍由原冻结 E104 和默认头识别。目标是检验第一阶段在正式 Full 中能否保住判对，以及第二阶段对判对的实际改变。此前源域机制检查在两阶段正式评分前已完成。现有两阶段正式成绩属于已暴露历史证据，本轮固定对称的两组阶段消融，无训练、调参或阈值选择。

同一批 15 台未见接收机、30,000 个物理包和七景，两条第一阶段读出逐包执行。原直通、旧复响应、原生 E104 恢复及两条完整两阶段读出来自原合法冻结盲预测。启动首步用真实源 U_s 和两个检查点验证第一阶段旁路等于原前向的中间输出。全部新增预测和原对照经过完整检查后，由独立本地程序连接真值。

执行代码 `{commit}`。冻结来源、命令和终止条件见 [预登记](experiment.json)。 [原两阶段正式 Full](../{previous}/report.md)
""",encoding='utf-8')
