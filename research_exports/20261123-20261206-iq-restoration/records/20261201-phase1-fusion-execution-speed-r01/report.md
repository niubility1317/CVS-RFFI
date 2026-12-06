# LoRa 与 WiSig 训练及正式预测加速

N607 使用 RTX 3090、FP32，关闭 TF32。加速提交 `d115dc869585d3e31c56153d8b314cd29b9d7253`。

## 训练

| 计时范围 | 原路径 | 加速路径 | 加速比 |
|---|---:|---:|---:|
| LoRa 40 步训练循环 | 7.26 秒 | 4.42 秒 | 1.64× |
| LoRa 含源样本准备 | 11.64 秒 | 9.00 秒 | 1.29× |
| WiSig 40 步训练循环 | 13.97 秒 | 8.51 秒 | 1.64× |
| WiSig 含源样本准备 | 27.06 秒 | 21.67 秒 | 1.25× |

CUDA Graph 重放前向、反传和梯度裁剪。每次检查损失、信道系数和梯度范数后执行原 AdamW 更新。两侧采用同种子、原损失和学习率，按原批次顺序各训练 40 步。LoRa 使用 200 个合法源 U 包及授权冻结 E104 同包表征，WiSig 使用 600 个合法源 U 包的两份独立模拟观察且保持 F-free。参数最大绝对差分别为 5.66e-07 和 6.24e-07。同源 smoke 默认头分类一致。

LoRa 峰值 CUDA 已分配 732→763 MiB，WiSig 为 1015→1044 MiB。这里的峰值对应短程对拍。

## 正式预测路径回放

| 计时范围 | 原路径 | 加速路径 | 加速比 |
|---|---:|---:|---:|
| LoRa clean 256 包 | 5.76 秒 | 4.67 秒 | 1.23× |
| LoRa 低城区 256 包 | 11.73 秒 | 5.93 秒 | 1.98× |
| WiSig 七景各 2048 包，含启动 | 38.90 秒 | 23.03 秒 | 1.69× |
| WiSig 七景预测阶段，最长工作进程 | 26.64 秒 | 11.03 秒 | 2.42× |

LoRa 回放采用历史相位保持模型、正式 Pluto-2 原生 Full 输入和 W24 E104 默认头。实测包括信道生成和恢复。CPU 信道渲染按物理包顺序与 GPU 推理重叠，恢复张量通过 DLPack 传给原正式特征提取。clean 和低城区共 512 条分类与归档完全一致。

WiSig 使用历史相位保持模型及相同的冻结默认头，单卡 GPU7 与三卡 GPU7／1／6 都逐景输出。两路的 14,336 条分类分别与归档完全一致。正式调度可使用至多三张卡，分片全部成功且七景齐全后写入冻结状态。

预测回放只使用历史已曝光 IQ 和归档盲预测，真值读取为 0。以上为共享节点实测和固定子集回放。完整测试矩阵的总耗时仍待后续正式运行测量。

WiSig 第一次测速的环境缺少 R17 工具文件，在载入阶段退出。r02 补入所需 Git 文件并完成验证；LoRa r01 持续运行至完成。两组发布均核对了归档、远端编译和进程身份，原失败日志已保留。

[LoRa 训练原始结果](project:/local_artifacts/20261201-phase1-fusion-execution-speed-r01/lora-fit.json) · [LoRa 预测原始结果](project:/local_artifacts/20261201-phase1-fusion-execution-speed-r01/lora-predict.json) · [WiSig 训练原始结果](project:/local_artifacts/20261201-phase1-fusion-execution-speed-r02/wisig-fit.json) · [WiSig 预测原始结果](project:/local_artifacts/20261201-phase1-fusion-execution-speed-r02/wisig-predict.json)
