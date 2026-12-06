from pathlib import Path

current = Path(__file__).resolve().parent
template = Path('project:/local_artifacts/20261128-phase1-lora-wisig-dura-source-drift-s2026113113-r01')
old = '20261128-phase1-lora-wisig-dura-source-drift-s2026113113-r01'
new = '20261128-phase1-lora-wisig-shared-gain-dura-s2026113121-r01'

collector = (template / 'collect_results.py').read_text(encoding='utf-8').replace(old, new)
for a, b in (
    ('structured_nuisance', 'shared_frequency_gain'), ('generic_nuisance', 'shared_packet_gain'),
    ('时变相位与干扰', '逐频点实增益'), ('原通用扰动', '包均值实增益'), ('gates.pt', 'model.pt'),
    ("""fit['steps']==4800""", """fit['steps']==6400 and fit['clean_calibration_ids']==512"""),
    ("""fit['arms']""", """fit['modes']"""), ('每条融合支路', '每条独立恢复路径'), ('个新增参数', '个参数'),
    ('固定上下文后的两阶段 B1 中位时延为 ', '原生 IQ 到恢复 IQ 的 B1 中位时延为 '),
    ('时延仅计两个恢复阶段和求解，', '时延包括信道和不确定性估计、复先验、实增益与两阶段求解，'),
    ('冻结专家、上下文与识别器的全链路耗时待正式验证。', '冻结识别器的全链路耗时待正式验证。'),
):
    collector = collector.replace(a,b)
start = collector.index("    intro=(")
end = collector.index("    result=", start)
intro = '''    intro = ('LoRa 8,192 点和 WiSig 256 点共用从原生 IQ 估计信道、逐频点实增益、可学习先验和两阶段展开的完整代码。'
             '两数据集分别从零训练。在各自已登记的合法 U_s 训练，隐藏 TX 真值。保留 512 个独立 U_s 包校准 Clean 门限，'
             '阈值均取 Clean 质量分数的 99.5% 分位。既有 DURA 和实增益只参与冻结对照。'
             '匹配控制把逐频点增益替换为包平均值，两臂初始化、数据、训练目标、步数和推理规则均相同。'
             'LoRa b200_mini_1 及 WiSig RX3 各用同一模式共享的 160 包。WiSig 的 40 包未进入两轮 RX3 专项筛查，'
             '120 包按固定种子补齐。全部 WiSig 包曾纳入早期 1,800 包评估。只有在两数据集所有预测均固定后，CPU 评分器才打开源域真值。')
'''
collector = collector[:start] + intro + collector[end:]
(current/'collect_results.py').write_text(collector, encoding='utf-8')
finalize = (template/'finalize_run.py').read_text(encoding='utf-8').replace(old, new)
finalize = finalize.replace('structured_nuisance', 'shared_frequency_gain').replace('Structured nuisance arm', 'Shared per-frequency real-gain arm')
(current/'finalize_run.py').write_text(finalize, encoding='utf-8')
