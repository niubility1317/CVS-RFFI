# WiSig Practical 源端模拟接收机会话交换

## 机制、权限和预算匹配

两侧共享原 DURA／实增益 R17 架构、数据一致性及源域 MAP 先验目标。原生 256 点 float32 I/Q、Tri-SIG-TIME SSL F0 默认头。配套对照为已完成的 20261202-phase1-wisig-r17-prior-target-s2026120589-r01。从该对照相同的合法源冻结初始权重 20261201-phase1-unified-inherited-fusion-source-s2026120171-r02 启动新训练，保持相同模型种子 2026120589、批量 15、1,200 步、损失、冻结默认头和固定末步选模。除此之外，训练用 6480 个合法源 U 的原 Clean、第一条 Practical 观测及原第二条视图的场景、随机流和物理包。只按第二条视图的场景桶，以种子 2026120929 置换已有模拟接收机会话，使每场景内虚拟接收机的次数不变，解除与真实源采集接收机／日期的绑定。真实源检查先用原会话重放第二条缓存，再生成交换观测。无 U 真 TX、硬伪标签、源 V、目标信号及测试统计参与训练、拟合或选模。

LoRa 使用同一 Full 原生生成器、1 MS/s、零边界和数值延迟补偿。WiSig 正式归档和比较用源视图均为 2,450 MHz、25 MS/s、residual/post-sync/no-EQ。WiSig 正式模拟会话与源增强不同，源视图不读目标会话参数。冻结 DURA v1.0 成绩作为历史匹配对照，训练路径不加载其权重。

## 固定筛查

14-7（index-2） 来自历史正式测试的最大接收机退化。固定种子 2026120789 的原 600 个有序物理包，预测 clean 和 Practical 低城区。登记面板有历史曝光。两侧全部预测固定后独立 CPU 评分，比较直通、匹配 DURA、实增益、候选、合法的预算匹配 R17 同包冻结预测，报告同包改对／改错、配对区间及 TX／日期分组。主要晋级要求是低城区对每个匹配恢复对照均净增至少 6 包且每半至少增 2 包，clean 相对强对照最多净减 1 包。达到再运行全部登记接收机和完整七景。真实源烟测、硬件、权重、数据接线或预测系统错误时停止当前 run 并保留结果。

## 发布和产物

提交 02dffa3074dde97a3466e222931e1f2032914cd2。N607 GPU 7，至少空闲 8192 MiB，FP32、TF32 关闭。工作目录 n607-project:/releases/20261202-phase1-wisig-r17-source-rx-crossover-s2026120929-r01-release。实际执行 <host-home>/.conda/envs/CVS-RFFI/bin/python -u -m experiments.pamf_lora_main.dura_real_gain_source_receiver_crossover_run dispatch n607-project:/releases/20261202-phase1-wisig-r17-source-rx-crossover-s2026120929-r01-release/runtime.json。独立输出 n607-project:/runs/20261202-phase1-wisig-r17-source-rx-crossover-s2026120929-r01。

本地发布命令 project:/local_envs/phase1-cu128/Scripts/python.exe -m experiments.pamf_lora_main.dura_real_gain_source_receiver_crossover_run publish --repo n607-project:/dura-real-gain-fusion/CVS-RFFI-repo --output project:\local_artifacts\20261202-phase1-wisig-r17-source-rx-crossover-s2026120929-r01\release --context project:\local_artifacts\20261202-phase1-wisig-r17-source-rx-crossover-s2026120929-r01\context.json --ssh-config project:/tools/n607_ssh_config --dataset wisig

预期真实源第二视图原会话逐值核对、交换计数、合法源拟合、固定权重、两景盲预测、源单包时延与独立分组评分。22 个聚焦用例及一次独立 P0/P1 复核。
