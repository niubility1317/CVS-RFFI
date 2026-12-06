# WiSig Practical 多尺度细节恢复筛查

## 固定候选与数据

保持原生 float32 [B,2,256]，通道 I、Q。锚点是完整冻结三段 R17。两侧共享三级正交 Haar 细节生成和反变换，各数据集分别训练。细节网络用当前包的原生锚点、接收差、R02 粗恢复差、原生实增益差及 R07 反投影创新。粗尺度由锚点固定，新增网络生成各级实增益和新的复数细节。单包最大相对编辑 18%，低于合法源 Clean 分位门槛时编辑上限为 2.7%。全部父分支来自核验过的固定源归档 20261201-phase1-unified-inherited-fusion-source-s2026120171-r02，LoRa 锚定实增益，WiSig 使用全部三段 R17。

6,480 个合法源 U／15 个会话，每批 96，3 轮 204 步。已校验同物理 Clean 和两次合法 Practical 模拟受扰输入。先对源 IQ 计算一次合法冻结分支，批量训练三级新细节。均方误差、两次受扰同包一致性及平滑归一化相位二阶差分组成损失，后者权重 0.35，时间间隔 1、4、16 点。Clean 训练项直接看同源 Clean 并保护原锚点。AdamW 初始学习率 0.0006，固定种子 2026121019，最终轮冻结。训练阶段不使用识别器、TX 标签或伪标签、源 V、目标 IQ、目标真值及统计。

## 筛查和停止

复用 14-7 预登记 600 物理包及其顺序，与 20261202-phase1-wisig-r17-observed-noise-s2026120999-r01 面板相同。LoRa 曾排除并行工作已登记的 480 物理包。Clean 与 Practical 低城区各一次。两个数据集均冻结全部盲预测后独立 CPU 接入真值；历史正式与同包开发结果有曝光。匹配对照用直通、固定 DURA 和合法原生实增益。独立评分还记录同次前向零修正锚点、历史正式版本、TX 及适用日期分组。低城区对两个恢复对照分别至少净增 6 包，两个固定半区各至少净增 2 包，Clean 各最多净减 1 包。达线的数据侧可开始完整七景。模型来源、资源、真实源检查、输出和物理 ID 对齐或预测完整性出现技术失败时停止对应 run，保留全部已写产物。

## 执行

N607 GPU 1 可用显存至少 6144 MiB，FP32、TF32 关闭。Git 9008a4d1d379b63af896f2b3d5b3954b66bd6ee0，10 项聚焦测试和一轮独立 P0/P1 复核通过。真实源检查首先运行。CWD n607-project:/releases/20261202-phase1-wisig-r17-lifted-detail-s2026121019-r01-release，命令 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_lifted_detail_run dispatch n607-project:/releases/20261202-phase1-wisig-r17-lifted-detail-s2026121019-r01-release/runtime.json，独立输出 n607-project:/runs/20261202-phase1-wisig-r17-lifted-detail-s2026121019-r01。预期产物包含源训练成本、冻结权重、盲物理顺序、两景预测、源单包时延和独立评分。
