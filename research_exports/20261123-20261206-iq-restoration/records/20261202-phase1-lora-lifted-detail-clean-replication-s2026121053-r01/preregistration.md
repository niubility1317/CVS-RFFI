# LoRa N210-2 原冻结细节权重的 Clean 复核

只复用 20261202-phase1-lora-r17-lifted-detail-s2026121011-r01 已冻结的源权重和原生实增益锚点。目标为用完全相同权重复核先前 Clean 提升是否跨同接收机样本重现。没有新增训练、调参、晋级或测试分数反馈。原 8192 点 LoRa 与冻结 W24 默认头保持。

用 20261202-phase1-lora-r17-split-detail-s2026121041-r02 已固定并完成预测的 600 个盲物理包，顺序及视图生成规范逐项保持。该组与第一轮多尺度模型的 600 包互斥。接收机早期全部登记物理包已有曝光。本轮只固定一景 Clean，逐包对照同批输入直通、匹配 DURA、原生实增益和同批分头模型。展示准确率、改对、改错、配对区间与 TX 分组。先确认两侧相同盲顺序及全部预测冻结，再由独立 CPU 评分读取真值。

N607 GPU 5，至少 8192 MiB。Git 429e5b4a7149ba0671ae28cf774f43d167a3c5b6，真实源无目标的已知权重和默认头检查先于目标。单次 P0/P1 复核和聚焦评分检查通过。遇到来源、资源、无目标检查、盲顺序或冻结不成立时停止并保留证据。CWD n607-project:/releases/20261202-phase1-lora-lifted-detail-clean-replication-s2026121053-r01-release，命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_lifted_clean_replica dispatch n607-project:/releases/20261202-phase1-lora-lifted-detail-clean-replication-s2026121053-r01-release/runtime.json。独立输出 n607-project:/runs/20261202-phase1-lora-lifted-detail-clean-replication-s2026121053-r01。预期为 Clean 盲预测、冻结状态、同物理配对和 TX 分组。
