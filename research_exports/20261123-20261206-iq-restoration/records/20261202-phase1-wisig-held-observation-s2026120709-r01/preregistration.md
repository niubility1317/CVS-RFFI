# WiSig Practical 包内留出融合

## 候选

基于已核验的原统一融合父版 20261201-phase1-unified-inherited-fusion-source-s2026120171-r02。保留原生实增益、R02、R07、R17 和两边原生 IQ 契约。锚点按原源端登记取 R17。单包内分别遮蔽下标模 8 为 0 和为 4 的原始采样。每折的 R02、R07 和两条恢复分支只看这一折的遮蔽 IQ，真实留出值只用于评估该折的信道残差。两折分别拟合保守正剂量，ridge 0.02。两折均支持的最小剂量不超过 0.50，再乘两折与全包编辑方向的最小正余弦。全包编辑相对锚点的 L2 幅度上限 0.20。拒绝编辑时保留完整原锚点。全部计算只用收到的同一物理包。

保留原模型权重，新增训练更新为 0。只对合法源 U 的 Clean 校准一个拒绝阈值，按 2026120709 在 15 个接收机会话各抽 64 包，共 960 包。阈值为原锚点相对 Clean 输入的编辑强度在各会话的 95% 分位最大值。合法源 Practical 仅用于真实权重烟测与 B1 测速。校准不加载识别器，不读源 U 标签、源 V、目标 IQ、标签及统计。预测按登记接同一冻结识别器默认头。

## 固定筛查

复用 20261202-phase1-wisig-r02-projection-s2026120669-r01 的 7-7（登记索引 10） 共 1,200 物理包，按原顺序比较 Clean 与 practical_low_urban。面板在历史正式和近期筛查中已有曝光。两侧两景全部预测固定后独立 CPU 接真值。匹配比较输入直通、DURA、实增益、所选源锚点、原归档融合及已正式测试的 R17。报告通过留出检验的非零编辑数、预测变化、同包改对和改错及分组。

相对 DURA 和实增益分别要求低城区净增至少 12 包、固定两半各至少 4 包，Clean 最多净少 3 包。达到门槛后再扩展全接收机七景。合规源契约沿用、未知或错误身份产物保留。已通过 27 项本地相关测试及独立 P0/P1 复核。

## 执行

代码 aee29676d0e8400e2199b29ea53dca01bbbd0c71，N607 GPU 5，启动空闲至少 8,192 MiB，FP32，TF32 关闭。CWD n607-project:/releases/20261202-phase1-wisig-held-observation-s2026120709-r01-release。队列命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_held_observation_run dispatch n607-project:/releases/20261202-phase1-wisig-held-observation-s2026120709-r01-release/runtime.json。独立路径 n607-project:/runs/20261202-phase1-wisig-held-observation-s2026120709-r01。预期真实源烟测日志、冻结权重和阈值、Clean 与 Practical 的源 B1 记录、两景盲预测和独立评分。遇到系统性数据、设备、源烟测或预测完整性错误停止相应实验，保留已有产物。
