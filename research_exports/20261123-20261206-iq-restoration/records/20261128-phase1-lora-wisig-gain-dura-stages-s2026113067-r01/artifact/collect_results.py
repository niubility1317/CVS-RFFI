import json
from pathlib import Path
import subprocess
import sys

local = Path('project:/local_artifacts/20261128-phase1-lora-wisig-gain-dura-stages-s2026113067-r01')
remote = 'n607-project:/runs/20261128-phase1-lora-wisig-gain-dura-stages-s2026113067-r01'
report = Path('project:/automation_reports/CV-SincNet/20261128-phase1-lora-wisig-gain-dura-stages-s2026113067-r01')/'report.md'
folders = {
    '': ['scores.json','state.json','lora.log','wisig.log','score.log'],
    'lora': ['complete.json','predictions.npz','smoke.json','timing.json'],
    'wisig': ['complete.json','predictions.npz','frozen-smoke.json','timing.json'],
    'fit-lora': ['gates.pt','fit.json','smoke.json'],
    'fit-wisig': ['gates.pt','fit.json','smoke.json'],
}
zh = dict(direct='直通',dura='双阶段 DURA',real_gain='独立实增益',stage_frequency='逐频点融合',stage_packet='整包门控')
views = {'clean':'Clean','practical_low_urban':'低城区'}


def pull():
    for folder, files in folders.items():
        path = local/'readback'/folder
        path.mkdir(parents=True, exist_ok=True)
        suffix = '/'+folder if folder else ''
        subprocess.run(['scp','-F','project:/tools/n607_ssh_config','-o','BatchMode=yes','-o','ConnectTimeout=8',
                        *(f'N607:{remote}{suffix}/{file}' for file in files),str(path)],check=True)


def load(relative):
    return json.loads((local/'readback'/relative).read_text(encoding='utf-8'))


def analyze():
    assert load('state.json')['status']=='ANALYZED'
    scores = load('scores.json')
    assert scores['status']=='ANALYZED' and scores['truth_last'] and scores['target_reads']==0
    assert scores['n_per_view']==160
    tables = ['| 数据集与场景 | 直通 | 双阶段 DURA | 独立实增益 | 逐频点融合 | 整包门控 |',
              '|---|---:|---:|---:|---:|---:|']
    pairs = ['| 数据集 | 场景 | 逐频点融合对比 | 改对 | 改错 | 净变化 | 95% 配对区间 |',
             '|---|---|---|---:|---:|---:|---:|']
    stats = []
    for dataset, who in (('lora','LoRa'),('wisig','WiSig')):
        fit=load(f'fit-{dataset}/fit.json')
        assert fit['status']=='SOURCE_FROZEN' and fit['steps']==3200 and fit['batch']==8
        assert all(fit[k]==0 for k in ('F_reads','V_reads','TX_reads','target_reads'))
        assert load(f'fit-{dataset}/smoke.json')['status']=='PASS'
        assert load(f'{dataset}/complete.json')['status']=='PREDICTIONS_FROZEN'
        assert load(f'{dataset}/'+('smoke.json' if dataset=='lora' else 'frozen-smoke.json'))['status']=='PASS'
        results=scores['results'][dataset]
        cand=results['candidates']['stage_frequency']
        control=results['candidates']['stage_packet']
        assert sum(g['n'] for g in results['per_tx'].values())==160
        for view,label in views.items():
            row=cand['correct'][view] | {'stage_packet':control['correct'][view]['stage_packet']}
            assert all(sum(group['correct'][view][mode] for group in results['per_tx'].values())==value for mode,value in row.items())
            cells = ' | '.join(f'{row[mode]}/160 （{100*row[mode]/160:.2f}%）' for mode in zh)
            tables.append(f'| {who} {label} | {cells} |')
            for mode,arr in (cand['paired'] | {'stage_packet':results['matched_ablation']}).items():
                value=arr[view]
                net=value['net']
                assert net==row['stage_frequency']-row[mode]==value['repairs']-value['harms']
                lo,hi=value['ci95']
                pairs.append(f"| {who} | {label} | {zh[mode]} | {value['repairs']} | {value['harms']} | {net:+} | [{lo:+.2f}, {hi:+.2f}] |")
        low='practical_low_urban'
        repaired=results['corrected_when_both_wrong']
        scope = results['both_experts_wrong'][low]
        t=load(f'{dataset}/timing.json')['timings']
        clean='通过' if cand['clean_pass'] else '未通过'
        low_pass='通过' if cand['low_urban_pass'] else '未通过'
        stats.append(f"- {who} 的 Clean 保持{clean}，低城区晋级线{low_pass}。两旧恢复器都判错的 {scope} 包中，"
                     f"逐频点融合纠正 {repaired['stage_frequency'][low]} 包，整包门控纠正 {repaired['stage_packet'][low]} 包。")
        stats.append(f"- {who} 的融合门控每条 {fit['parameters']:,} 个新增参数，两臂合计用时 {fit['seconds']/60:.2f} 分钟，"
                     f"峰值已分配显存 {fit['peak_cuda_bytes']/2**30:.2f} GiB。输入和作用估计固定后，"
                     f"逐频点与整包门控的两阶段 B1 中位时延分别为 {t['stage_frequency']['median_ms']:.2f} 和 {t['stage_packet']['median_ms']:.2f} ms。")
    table='\n'.join(tables)
    matrix='\n'.join(pairs)
    status='\n'.join(stats)
    return '\n\n## 独立评分与成本\n\n' + (
       '两套实验共享时频先验、对角实增益和展开求解实现，各自加载来源已核实的本域整包实增益和双阶段 DURA 权重。'
       '在每个阶段，实增益门控同时调节 DURA 先验与两步 CG 的贡献。匹配消融把同一网络的输出平均为整包标量。'
       '两臂以相同参数从零初始化，LoRa 使用 25,198 个 U_s 包，WiSig 使用 52,604 个 U_s 包。'
       '每臂用相同源批次做 3,200 步，每批 8 包。训练由同条 IQ 和通用模拟配对监督，使用 IQ 误差、相邻差分误差、弱频谱误差和中间阶段 IQ 误差。'
       '拟合未读取识别器权重或输出、TX 标签、V 与目标数据。LoRa 冻结实增益父版权重来自历史已授权 E104 指导。'
       '\n\nLoRa b200_1 和 WiSig 物理 RX3 各 160 包，两景使用相同物理记录，排除三轮既有面板。'
       '源 V 独立评分在两套预测全部固定后开始。WiSig 源 V 的 1,800 包母集有历史曝光。\n\n'
    ) + table + '\n\n' + matrix + '\n\n' + status + '\n\n' + (
       '逐 TX 数据保存在独立评分。时延为两阶段推理实测，冻结实增益、上下文构建及分类头未计入。'
       '完整六景均值、正式 Clean、日期分组及全接收机结果待对应 Full 测试。\n\n'
       '[冻结权重、评分、逐 TX 和日志](project:/local_artifacts/20261128-phase1-lora-wisig-gain-dura-stages-s2026113067-r01/readback)\n'
    )


if __name__=='__main__':
    pull()
    summary=analyze()
    current=report.read_text(encoding='utf-8')
    if '## 独立评分与成本' in current:
        raise ValueError('Already recorded')
    current=current.replace('当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）','当前登记状态：ANALYZED（源域筛查完成）')
    report.write_text(current.split('## 结果与覆盖')[0].rstrip()+summary,encoding='utf-8')
    sys.stdout.write(summary)
