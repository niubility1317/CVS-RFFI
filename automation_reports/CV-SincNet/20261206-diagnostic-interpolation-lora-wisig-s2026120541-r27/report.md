# Continuous timing fractional-delay source-V diagnostic

- run_id：`20261206-diagnostic-interpolation-lora-wisig-s2026120541-r27`
- group_id：`phase1-unified-lora-wisig-restoration`；类别：`diagnostic`；阶段：`Phase1`
- 配置与矩阵：[experiment.json](experiment.json)；状态记录：[events.jsonl](events.jsonl)
- 当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）

## 目的与对照

On 600 frozen source-V packets per side, describe each r26 model predicted fractional delay and estimate linear interpolation spectral retention using only the received IQ spectrum.

## 数据、seed与模型来源

实际数据契约、权限例外、完整seed角色、checkpoint来源和选择规则见experiment.json。
逐行配置通过config_ref/resolved_config_ref定位；待补项必须在对应生命周期补齐。

## 执行与存储

命令、环境、CWD、commit、launch owner、输出和日志路径见experiment.json。
实际PID/GPU、读取时间、remote readback、失败或替代关系在此追加，并用record命令记录证据指针。

## 结果与覆盖

尚无结果。按预登记artifact逐项记录路径和缺项；保留每row与RX/day/TX/scene/K/seed的对应关系。
源域训练完成、预测完成、评分完成及协议有效性分别陈述。不得用总索引或旧状态证明当前运行。

## 交接

记录已完成、当前run/commit、证据路径、阻塞与下一步；恢复先查原run，不重复启动。

## Source-V fractional timing and spectral retention

VERIFIED on the 600 frozen source-V received packets per dataset and scene, without TX truth, target access, classifier, or training. Retention is the packet-spectrum-weighted interior frequency response of linear interpolation, excluding reflected-edge effects; it is not a whole-network energy measurement.

| Dataset | Scene | Model | Delay p05 / median / p95, samples | Estimated power retention p05 / median / p95 |
|---|---|---|---|---|
| lora | clean | soft1 | 0.409/0.514/0.650 | 0.987/0.988/0.989 |
| lora | clean | soft3 | 0.566/0.736/0.963 | 0.988/0.990/0.998 |
| lora | practical_low_suburban | soft1 | 0.400/0.721/1.939 | 0.914/0.987/0.997 |
| lora | practical_low_suburban | soft3 | 0.551/1.088/3.296 | 0.905/0.988/0.998 |
| lora | practical_low_urban | soft1 | 0.455/1.045/3.017 | 0.670/0.963/0.996 |
| lora | practical_low_urban | soft3 | 0.639/1.657/5.169 | 0.668/0.960/0.997 |
| wisig | clean | soft1 | 0.098/0.131/0.182 | 0.814/0.864/0.902 |
| wisig | clean | soft3 | 0.124/0.172/0.252 | 0.765/0.828/0.879 |
| wisig | practical_low_suburban | soft1 | 0.140/0.351/0.503 | 0.686/0.715/0.827 |
| wisig | practical_low_suburban | soft3 | 0.166/0.471/0.698 | 0.674/0.720/0.804 |
| wisig | practical_low_urban | soft1 | 0.087/0.194/0.482 | 0.691/0.793/0.877 |
| wisig | practical_low_urban | soft3 | 0.107/0.251/0.665 | 0.685/0.757/0.851 |

LoRa Clean median learned delay is 0.514 samples for soft1 and 0.736 for soft3; its estimated median interpolation power retention remains about 0.988 and 0.990, respectively. WiSig low suburban median retention is about 0.715 and 0.720. These descriptions do not establish that attenuation alone caused a classification change. A shared amplitude-preserving fractional-delay operator with an exact adjoint is a testable alternative.

Readback: `E:\type10-7\local_artifacts\20261206-diagnostic-interpolation-lora-wisig-s2026120541-r27`.
