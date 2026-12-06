# 实验接续记录

固定训练：LoRa 20261130-phase1-lora-multiview-s2026114913-r01；WiSig 20261130-phase1-wisig-source-r17-mv-s2026114961-r01。固定正式预测：LoRa 20261130-phase1-lora-multiviewformal-s2026114929-r01；WiSig 20261130-phase1-wisig-source-r17-formal-s2026114969-r01。B1 测时：LoRa 20261130-phase1-lora-multiview-b1-s2026114945-r01；WiSig 20261130-phase1-wisig-source-r17-b1-s2026114977-r01。

依据各 run 的 state.json、PID、CWD、cmdline、fit.log 和实际预测记录核实进度；保留全部训练和其他 owner 进程。用户新增两方法各测两数据集后，四套正式预测均达到 PREDICTIONS_FROZEN 后才独立评分。LoRa 从 N607 拉取该 formal run 的 predictions 目录及 predictions-frozen.json 至该 run 本地 readback；以 experiments.pamf_lora_main.dura_real_gain_formal_score 的 lora 子命令，control-root 指向 project:/local_artifacts/20261129-phase1-phasegain-formal-r01/controls/lora-r69，historical-root 指向同目录下 lora-historical/predictions，dataset 指向 F:/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers，输出唯一 readback/scores.json。确保已固定的 105 个预测文件及身份校验通过再连接真值。

WiSig 在该 formal release 的 CPU 独立进程中运行同一 scorer 的 wisig 子命令，project 为 N607 项目根、candidate-run 为上述 WiSig formal run、CUDA_VISIBLE_DEVICES 为空，输出该 run 的独立 scores.json；先核查输出不存在，若 SSH 结果未知先读回状态，不重复提交。回收两套 fit.json、scores.json、b1.json；逐景、配对区间和逐 RX/TX/day 表可使用 project:/local_artifacts/20261130-phase1-lora-staged-repair-r01/format_scores.py。WiSig label 0–5 分别为 TX14-10、TX14-7、TX20-15、TX20-19、TX6-15、TX8-20；LoRa 数据未提供逐包日期。

正式报告分别比较直通、同契约 DURA、实增益和本候选，按六景均值、低城区、clean 的较强对照及逐景和分组退化判断。历史目标测试已曝光；不把已评分目标数据用于训练、阈值、训练步数或 checkpoint 选择，亦不称为未曝光盲测。失败或未达标均保留，不标目标完成。

2026-11-30 来源更正：原 WiSig s4921 使用 DURA v1 教师，该版本在历史目标结果公布后指定，指定依据未完全核实；按预登记来源错误停止所属 worker，原产物保留。上文 WiSig 已改为使用目标访问前源域固定 R17 教师的从头替代版。详细来源、独立审查和权限见 [替代版预登记](../20261130-phase1-wisig-source-r17-mv-r01/preregistration.md)。旧 WiSig DURA 依赖候选的数值保留，资格暂列 PROTOCOL_VALIDITY_UNVERIFIED。

## 用户新增要求：两方法各测两数据集

用户确认两种融合方法分别在 LoRa 和 WiSig 从头训练及正式测试，共四组；现有 multiview 两组构成第一方法。第二方法以历史相位保持融合为设计线索，但全部候选恢复器新初始化、采用各自合法源训练；旧 LoRa 授权未核实的实用扰动和精确作用监督不复用，WiSig 不以 DURA v1 作候选教师。方法、源码、全部 run ID、预算、权限与矩阵见 [四组扩展预登记](../20261130-phase1-two-method-phase-scratch-r01/preregistration.md)。在第二方法目标预测与任何本轮新评分之前登记；四组完整预测全部固定后才独立评分。历史测试已曝光。

第二方法 commit `0a4e61e908b944e4e9e7630ddd2f4ce613e94ca7` 已推送并独立核对远端 OID。两套真实源训练三阶段及预测首步 source-U no-query smoke 经一次独立 P0/P1 审查通过；smoke 使用临时内存候选，正式预测仍以新训练权重首步 smoke。WiSig B1 导入顺序问题已修复并经该项定向复核通过；历史 DURA 只在正式预测完成后的 B1 对照加载。15 项聚焦测试通过，N607 预检、六个 release 传输与远端编译通过。

第二方法 LoRa 源训练 `20261130-phase1-lora-phase-scratch-s2026115001-r01`（worker 2978433、GPU3），正式预测 `20261130-phase1-lora-phase-formal-s2026115017-r01`（controller 2979318），时延 `20261130-phase1-lora-phase-b1-s2026115033-r01`（controller 2980501）。WiSig 源训练 `20261130-phase1-wisig-phase-scratch-s2026115009-r01`（worker 2978434、GPU7），正式预测 `20261130-phase1-wisig-phase-formal-s2026115025-r01`（controller 2979305），时延 `20261130-phase1-wisig-phase-b1-s2026115041-r01`（controller 2980508）。按实际 state/PID/log 核实进度，保留其他 owner。

进度更新：第二方法 LoRa 已完成 18000 步、冻结 105 个预测文件并完成 B1；其 manifest、全部预测、fit 和 B1 均已回收至 formal run 的 readback。WiSig 当前尚在训练，formal 与 B1 控制器已就绪；核实实时 state 再继续。四组预测都固定之前不连接任何本轮目标真值。

第一方法 LoRa 七景 105 预测文件已冻结并回收至其 formal run 的本地 readback，独立确认 15 RX×7 景和 `target_truth_read=false`。训练 fit、B1 已回收；B1 中位数 G+F 候选 146.202 ms、同次对照 49.218 ms，详见 [LoRa 报告](../20261130-phase1-lora-multiviewformal-s2026114929-r01/report.md)。第一方法 WiSig 也已完成 18000 步训练、冻结全部 168000×7 预测并完成 B1；manifest、fit 和 B1 已回收至其 formal run 本地 readback，目标真值未连接。B1 候选 G+F 中位 177.912 ms、固定 DURA 对照 26.649 ms，详见 [WiSig 报告](../20261130-phase1-wisig-source-r17-formal-s2026114969-r01/report.md)。所有实际准确率、合规与达标判断仍待四组预测冻结后的独立评分。

评分沿用上文对应数据集的相同 scorer：新增 LoRa formal run 的 105 个 prediction 文件和冻结清单回收至该 run 本地 `readback`，使用相同 LoRa 控制根与原始数据；新增 WiSig 使用 formal release 内 CPU truth-last scorer，`--candidate-run 20261130-phase1-wisig-phase-formal-s2026115025-r01`，新 run 独占 `independent-scores.json`。四个 formal run 分别回收 fit、scores、B1 并按各自 prereg/report 补写逐景、同包配对、分组、成本、来源和达标结论。先核对目标 run scorer 输出不存在，SSH 不确定时先只读核实，避免重复提交。不得仅凭第一方法的评分选第二方法 checkpoint 或修改训练。
