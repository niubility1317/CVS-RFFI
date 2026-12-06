from pathlib import Path

root=Path('project:/local_artifacts/20261128-phase1-lora-wisig-dura-source-drift-s2026113113-r01')
old='20261128-phase1-lora-wisig-dura-train-bound-s2026113097-r01'
prior=root.parent/old
run='20261128-phase1-lora-wisig-dura-source-drift-s2026113113-r01'
for filename in ('collect_results.py','finalize_run.py'):
    text=(prior/filename).read_text(encoding='utf-8').replace(old,run)
    text=(text.replace('train_bounded','structured_nuisance').replace('post_bounded','generic_nuisance')
              .replace('训练内限幅','时变相位与干扰').replace('仅推理限幅','原通用扰动')
              .replace('Train-bounded reference arm','Structured nuisance arm'))
    if filename=='collect_results.py':
        left=text.index('    intro=')
        end=text.index('    result=',left)
        intro='''    intro=('两套数据使用完全相同的增量 DURA 结构和通用扰动代码。冻结参考按本域登记，LoRa 为原生实增益，WiSig 为原 R69。'
           '两臂相同随机初始化、合法源 IQ 抽样、基础模拟、优化器、32,685 参数及 4,800 步预算。'
           '每步取 8 个物理包，各模拟两次。候选在共同基础扰动上用独立随机流叠加包内相位轨迹和部分跨块相关干扰。'
           '基础模拟中逐点相同的 Clean 配对保持原样。两臂训练损失相同，均只在推理时应用同一 3088 号方差映射及新增改动 RMS 上限。'
           'LoRa 合法源训练 25,198 包，WiSig 52,604 包，无识别器、TX 标签、V 或目标拟合访问。\\n\\n'
           'LoRa b200_1 和 WiSig RX8 各 160 个新源 V 物理包，排除九轮先前面板。'
           'WiSig 源 V 母集存在历史曝光。两个数据集均先冻结全部预测，再由独立 CPU 接入真值。\\n\\n')
'''
        text=text[:left]+intro+text[end:]
    (root/filename).write_text(text,encoding='utf-8')
parent='20261128-phase1-lora-wisig-dura-spectral-guard-s2026113103-r01'
template=(root.parent/parent/'diagnose_source_nuisance.py').read_text(encoding='utf-8')
text=template[:template.index('with torch.no_grad():\n    clean=iq')].replace(parent,run)
text=text.replace('modes = screen.SPECTRAL_MODES','modes = screen.DRIFT_MODES')
text+="""
from experiments.pamf_lora_main.gain_dura_nuisance import add_packet_nuisance

def nearest(summary, observed):
    target=np.asarray(observed['block_scalar_residual'])
    severity=np.asarray([row['block_scalar_residual'] for row in summary])
    distance=np.abs(severity - target[None,:])
    ids=distance.argmin(0)
    selected={key:[summary[int(draw)][key][i] for i,draw in enumerate(ids)] for key in observed}
    return dict(medians=compose([selected]), median_strength_error=float(np.median(distance.min(0))))

with torch.no_grad():
    clean=iq('clean')
    observed=scores(iq('practical_low_urban'),clean)
    rng=torch.Generator().manual_seed(2026113213)
    nuisance=torch.Generator().manual_seed(2026113214)
    generic,structured=[],[]
    for _ in range(16):
        baseline=fitted.source_training_pair(clean,rng)
        candidate=add_packet_nuisance(*baseline,nuisance)
        generic.append(scores(baseline[1],clean))
        structured.append(scores(candidate[1],clean))
report=dict(dataset=dataset,actual_source_V_n=24,source_diagnostics_seed=2026113213,source_nuisance_seed=2026113214,
            paired_simulations_per_condition=384, F_reads=0,source_truth_reads=0,target_reads=0,
            actual=compose([observed]), generic=compose(generic),structured=compose(structured),
            severity_matched_generic=nearest(generic,observed),
            severity_matched_structured=nearest(structured,observed))
print(json.dumps(report,indent=2))
"""
(root/'diagnose_drift.py').write_text(text,encoding='utf-8')
