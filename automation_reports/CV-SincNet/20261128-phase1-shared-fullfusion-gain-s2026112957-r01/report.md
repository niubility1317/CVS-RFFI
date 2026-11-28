# 共享相位跟踪、整包实增益与 DURA 物理求解完整融合

- run_id：`20261128-phase1-shared-fullfusion-gain-s2026112957-r01`
- group_id：`phase1-crossdata-shared-dura-realgain`；类别：`comparison`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 实际状态：两数据集固定源训练完成；目标开发测试已独立评分，均未通过筛查。

## 目的与对照

组合逐包相位跟踪、整包逐频实增益和 DURA 两步物理求解，在各自合法源 U 独立训练。

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

N607 发布 VERIFIED：代码 `eb69ddaa2fc2e224c1012d53160f88012f05070f`，单归档传输校验及远端编译通过。控制器 4176033、LoRa worker 4176047/GPU 2、WiSig worker 4176048/GPU 3；两侧真实 checkpoint 源 U smoke 验证了相位、实增益和末先验梯度。独立 P0/P1 审查未发现阻断问题，相关测试 7 项通过。

## 结果与覆盖

两侧训练均完成固定 1000 步并冻结，实际权重位于 N607 `runs/20261128-phase1-shared-fullfusion-gain-s2026112957-r01/{lora,wisig}/{gain.pt,prior_last.pt}`；每侧 `fit.json` 留有训练来源和成本。LoRa batch 2、2000 次 U 包曝光，训练 1056.20 秒、CUDA 峰值 560079360 字节；WiSig batch 16、16000 次 U 包曝光，训练 626.77 秒、CUDA 峰值 219068928 字节。对应冻结教师分别为 LoRa W24 E104 与 WiSig Tri-SIG-TIME SSL F0 默认头；训练用教师对源 clean 的软预测作 KL 目标，隐藏 U 的真实 TX，训练期间目标及源 V 读取次数均为 0。LoRa 实增益父专家的历史训练另有伪标签祖先。

两侧共用整包相位跟踪、逐频实增益、R17 末先验有界差和两步物理求解差分；各自合法源训练及权重独立。新增相位／增益模块 12867 参数，可训练的 R17 末先验 835842 参数，完整 R17 为 4665073 参数；这些数字不是包括所有父专家及教师的端到端总参数。训练成本含新增教师前向，实际完整链推理时延和总参数仍待实测。

LoRa 初始化锚点为本数据集实增益，WiSig 为自身 R17，均依据先前已曝光源 V 固定。目标数据未用于训练、阈值拟合或权重选择。目标小规模测试结果及以前结果曝光见[独立目标评分](../20261128-phase1-shared-fullfusion-target-pilot-s2026112957-r01/report.md)：LoRa 低城区 117/200，实增益 118/200；WiSig 179/259，R17 182/259、DURA v1 172/259。两侧均未通过预登记筛查。源 V 仅为参考，不作为性能达标依据。

## 交接

保留权重、真实预测与负结果，不启动此版本完整矩阵。其余正式测试、完整对照及端到端成本仍待完成。
