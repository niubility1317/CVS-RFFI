# R65 spectral28 正式评测预登记

用户在知悉原双侧源域门槛未通过后，明确指定直接评测 R65 `spectral28`。本次固定现有 model seed 2026120541；LoRa 和 WiSig 各自源 U 从零训练的独立权重，禁止混用样本或权重。历史 Full/Main 结果按已曝光固定基准复验表述。预测 run `20261206-phase1-r65-spectral28-formal-lora-wisig-s2026120541-r71`，仅待两侧 Clean 和六个 Practical 的全部物理包预测冻结后独立评分。LoRa 处理原始 8192 点 IQ，再使用原 W24 八 chirp 输入和默认分类头；WiSig 处理 256 点 IQ，使用原默认头。

验收口径事前固定：LoRa 同包强对照为原生实增益 `real_gain`，WiSig 为 DURA v1.0 `dura_v1`；评分数据中的 `fusion` 列为本次 R65 候选。按 `observation_gain_recipe.json` 的 formal 配置逐侧比较点估计：Clean 与六景均值分别最多低 0.25 个百分点、低城区最多低 0.5 个百分点、每个 Practical 单景最多低 1 个百分点；每个样本量至少 100 的 RX 或 TX 子组，每景最多低 2 个百分点。分别报告单景及六景的同包改对、改错和接收机分层 95% 区间；严格优于强对照需对应配对区间下界大于 0。此处只记录一个实际训练种子，未完成三种子不得报告三种子统计。其他对照按可获得性保留，其中 LoRa 原固定 DURA v1 的同契约权重不可用。

预测和评分独立，LoRa 真值侧使用 G 盘原始测试归档；WiSig 真值侧在 N607 使用现有独立 scorer。两侧预测全集冻结前不打开本次评分真值。结果不可回流训练、阈值或候选选择。

## 评分结果

两侧全部七景预测冻结后完成独立 truth-last 评分；本次单种子两侧均未满足强对照非劣阈值。完整七景比较、分组差值、净纠错、置信区间及评分口径见同组正式测试报告 `../20261206-phase1-r65-spectral28-formal-lora-wisig-s2026120541-r71/report.md` 和逐组 CSV。两个评分源文件及独立门槛计算 JSON 均保存在本机 local_artifacts 同 run 目录。
