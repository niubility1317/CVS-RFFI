# WiSig 多场景融合：源预选 R17 教师替代版

## 来源更正与假设

原 WiSig s4921 候选训练使用 DURA v1 作为波形教师。DURA v1 的阶段权重是源训练固定末步，但历史材料显示默认版本是在完整目标七景与时延结果公布后指定；现有记录未能核实该决定是否使用目标指标，且 R65 上游的历史选择理由也有曝光。按 checkpoint 来源禁令，该教师暂列 CHECKPOINT_PROVENANCE_UNVERIFIED。前次 run 按预登记来源错误停止条件终止所属 worker，保留产物；已有 DURA 依赖候选及其结果暂列 PROTOCOL_VALIDITY_UNVERIFIED，不据此认定污染已证实，也不用于干净泛化有效汇总。

本版从随机初始化训练与 LoRa 本轮相近的两阶段 DURA 架构、R17 物理分支和逐频实权重；不载入原 DURA v1 checkpoint。两条学生分支均用原 WiSig R17 unroll_unshared E20/4940 作源波形教师，联合阶段对两分支各追加 0.5 倍教师保真损失。R17 在其目标访问前按源域规则选定并固定；其源 V 资格判断曾使用冻结 F50 及源 V 标签，这属于教师历史选型信息，本候选训练不读取 F、TX、伪标签或 V。教师来源及原始先验成本见原 R17 报告和训练谱系。该替代同时改变教师，故与先前多场景候选的差异不能单独归因于某个组件。

## 训练与固定规则

源 U 选取 5 个源接收机×3 日期、每域300个，共4500个，真实 TX 隐藏。固定种子 2026114961，源包选择种子 2026114965；为每包生成六种源 practical residual/post-sync/noEQ 视图，场景轮换，不使用目标包、目标统计、源 V 或识别器。三阶段锚点、R17 物理、联合各6000步，共18000步；每阶段 AdamW 重置，1e-4 余弦降至 1e-6、权重衰减1e-4、梯度裁剪1。主损失为2倍 R17 教师波形误差、0.1倍 clean 波形误差、2倍 clean 输出保持；联合阶段每分支另加0.5倍相同教师损失。训练固定末步 checkpoint，不依据源 V 或目标选模。

源训练 run 20261130-phase1-wisig-source-r17-mv-s2026114961-r01，N607 GPU5，空闲显存至少4096 MiB，一个本 run worker。候选/配置 commit 3fffeac25756dc633e64fd8dad2d8558cbbd3192。独立 P0/P1 核查及真实源 U 和真实 R17 的三阶段 smoke 通过：按真实15域抽45包生成六景，临时每阶段1步，全部指定梯度有限非零，峰值939937792字节；源预测入口以临时内存模型和冻结默认头完成真实源两包前向，torch.load 钩子禁止 DURA v1 checkpoint，未访问目标或写远端持久文件。训练后正式入口首步再用实际新 checkpoint 执行同路径无 query smoke。协议越界、来源错误、输出冲突、非有限或系统性技术失败时停止；负准确率不构成停止条件。

## 正式测试、对照和曝光

LoRa 已有合法源配置候选 20261130-phase1-lora-multiview-s2026114913-r01 继续；其正式预测 20261130-phase1-lora-multiviewformal-s2026114929-r01。WiSig 新候选正式预测 20261130-phase1-wisig-source-r17-formal-s2026114969-r01、时延 20261130-phase1-wisig-source-r17-b1-s2026114977-r01。分别使用原登记 LoRa 15 RX×2000 包与 WiSig 168000 包、clean及六种 practical、冻结识别器默认头和同包控制。所有预登记预测固定后再独立 truth-last；按各数据集较强可用对照逐项判断六景均值、低城区、clean，报告单景、RX/TX/day、同包改对改错及配对区间。

按用户指令，历史固定 DURA v1 仍作为已曝光的对照列报，但不作为本替代候选的训练教师或候选预测的权重来源；单独的时延对照允许加载历史 DURA 以计时。历史完整测试与开发面板已曝光，不能声明本轮为未曝光盲测，目标数据和统计不参与训练、阈值或 checkpoint 选择。

## 历史祖先证据补充

R69 四路线登记显示 stage2 继承 R65 prune_after10，后者直接继承 R46/M35。R65 训练登记的 provenance_verdict 明确写明其 R46 源末权重由用户在历史正式结果曝光后指定，声明范围为工程比较；R69 登记同样披露 R65 的人选发生于历史正式曝光后。该时序与工程范围增加来源疑问，但登记未陈述目标指标实际参与指定的证据。以上只支持资格未核实，不升级为污染已证实。原 R17 自身按当前项目既有明确记录在其目标访问前完成源域选定，替代训练沿用这一来源并披露源 V/F50 的选型作用。

证据：[R65 登记](../20261021-phase1-restoration-R46-delayed-prune-s2026092701-m2-r65/experiment.json)、[R69 登记](../20261021-phase1-restoration-R65-four-route-s2026092701-m4-r69/experiment.json)、[用户指定 DURA v1](n607-project:/dura-real-gain-fusion/CVS-RFFI-repo/experiments/pamf_stage2_inference/frozen_version.json)。
