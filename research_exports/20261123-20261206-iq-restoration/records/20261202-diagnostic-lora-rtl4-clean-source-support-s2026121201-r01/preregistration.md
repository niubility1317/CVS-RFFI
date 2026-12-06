# lora 实际风险接收机的原恢复机制复核

从历史原融合版 Clean 退化最大的 RTL-4 全 2,000 条盲记录，以固定种子 2026121201 无放回取 600 个盲序号，原生 8192 点 Clean。读取固定最近一版源支持权重，只走其原推理规则。比输入直通、LoRa 适配 R69、原实增益与同次旧锚。既有 N210-2 结果使用不同接收机；当前 RTL-4 也有完整正式结果历史曝光。

冻结预测和同次锚，独立报告逐 TX 净变化与配对区间。

此批只读诊断，拟合、阈值调整、继承、识别器变更和目标前处理适配全部为零。R69 加载仅用于本实验的冻结组件和原对照输出。冻结波形端点统计用于归因，保留各组差异。两边所有预登记矩阵固定后，独立 CPU 再接真值。测试执行错误、历史对照无法复现、任一固定矩阵缺失或判决格式不合时保留产物并停止评分。诊断无需设新的晋级门槛。

N607 普通账户，在 GPU 3、0、5、7、6 中按可用显存选择，至少 8,192 MiB。提交 4694267d7eedd70b6d4748c7c967ab60c4914417，独立 P0/P1 和聚焦形状、真值角色、冻结作用及轴向统计检查。CWD \home\<host-user>\2510044040\CV-SincNet\releases\20261202-diagnostic-lora-rtl4-clean-source-support-s2026121201-r01-release。启动 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_component_replay dispatch \home\<host-user>\2510044040\CV-SincNet\releases\20261202-diagnostic-lora-rtl4-clean-source-support-s2026121201-r01-release/runtime.json。输出 \home\<host-user>\2510044040\CV-SincNet/runs/20261202-diagnostic-lora-rtl4-clean-source-support-s2026121201-r01。预期产物为真实源权重检查、预固定面板、预测和冻结标记、独立同包配对评分。
