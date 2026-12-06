# WiSig 十类信道同包恢复压力测试

冻结指纹特征版使用同一组逐包信道恢复规则和本数据集已冻结权重。与输入直通、原实增益和正式 DURA 同包适配对照接收完全相同的 IQ。保持原默认头与分类前处理。

采用十类各一个预先固定的较难条件，再做 Clean。Practical Low Urban 沿用原正式同包观测。旧卫星与弱 LEO 用历史配置，LoRa 使用 1 MHz／868.1 MHz。其余七族沿用引用矩阵原有的抽头和噪声生成规则，延迟按各自原生采样点计，包内相位变化按包长坐标定义。LoRa 保持 8,192 点，WiSig 保持 256 点。

固定接收机 index-7，200 个物理包，种子 2026120409。使用 WiSig Main 已登记索引 7，排除指纹版已测的 1,200 个同接收机包。历史正式 Practical 七景已曝光。按族报告准确率、同包改对改错与 95% 配对区间，十族等权均值、最差一族、每 TX 与可用日期。全部数据集和方法盲预测封存后才读取真值。本次是独立的小规模跨干扰验证。

## 最小矩阵

- `clean`
- `practical/practical_low_urban`
- `weak_leo/leo_low_elev_weak`
- `legacy_sat/storm_mp`
- `sparse_doppler/sparse_wide`
- `image_ar/colored_reverse`
- `multipath_burst/impulse_heavy`
- `fractional_clock/stress`
- `accelerating_doppler/stress`
- `time_selective/stress`
- `narrowband/stress`

## 执行

N607 GPU 6，单卡逐对照，至少 8,192 MiB。FP32，关闭 TF32。提交 `f879f3791ef1368e3e62f3813d36ce01200a978f`。工作目录 `n607-project:/releases/20261201-phase1-wisig-cross-channel-s2026120409-r01-release`。命令 `<host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_cross_channel_screen dispatch n607-project:/releases/20261201-phase1-wisig-cross-channel-s2026120409-r01-release/runtime.json`。不可覆盖输出 `n607-project:/runs/20261201-phase1-wisig-cross-channel-s2026120409-r01`。真实源权重烟测、输入契约、盲预测行或渲染失败时停止该子任务，保留产物。
