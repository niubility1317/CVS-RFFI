from pathlib import Path

root = Path('project:/automation_reports/CV-SincNet')
details = {
    '20261129-phase1-shared-scratch-dura-realgain-s2026112963-r01':
        'N607 正在从头训练：LoRa PID 1553521/GPU 7、WiSig PID 1553522/GPU 3。两侧源 U 与冻结教师 smoke 已通过，各固定 10000 步。全部恢复器参数从新种子初始化；权重固定后进入独立正式预测。',
    '20261129-phase1-shared-scratch-formal-s2026112963-r01':
        'N607 控制器 PID 1566445 已核实，等待两个从头训练权重固定。候选七景预测将新算；四路同包对照仅在原完整矩阵冻结后复用。两侧全部预测固定后才开放独立真值评分。',
    '20261129-phase1-shared-scratch-formal-score-s2026112963-r01':
        'N607 WiSig 评分接力 PID 1568254 与本机 LoRa 接力 PID 42872 已核实，均等待两个数据集完整预测冻结；当前未连接真值。',
    '20261129-phase1-shared-scratch-relaxed-s2026112967-r01':
        'N607 正在从头训练逐包松弛融合：LoRa PID 1585162/GPU 5、WiSig PID 1585163/GPU 0。两侧源 U 与冻结教师 smoke 已通过，各固定 10000 步。该版借鉴此前两侧小幅净增的逐包松弛 MAP，但重新训练完整恢复器，性能须独立正式测试。',
    '20261129-phase1-shared-scratch-relaxed-formal-s2026112967-r01':
        'N607 控制器 PID 1589628 已核实，等待两侧固定训练末步。候选七景预测新算；四路同包对照仅在原完整矩阵冻结后复用。全部预测冻结后开放独立评分。',
    '20261129-phase1-shared-scratch-relaxed-formal-score-s2026112967-r01':
        'N607 WiSig 评分接力 PID 1590993 与本机 LoRa 接力 PID 28124 已核实，均等待两个数据集完整预测冻结；当前未连接真值。',
}
for run, detail in details.items():
    path = root/run/'report.md'
    text = path.read_text(encoding='utf-8')
    text = text.replace('当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）', '当前状态：已启动；实时状态以独立进程和 state.json 为准')
    if '## 本轮运行证据' not in text:
        text += '\n## 本轮运行证据\n\n' + detail + '\n'
    path.write_text(text, encoding='utf-8')
