# 源配对参考相位与冻结识别器判决

实验 `20261206-diagnostic-reference-gauge-lora-wisig-s2026120541-r45`；代码 `5b5b20530157a2ae7bce3fa620b7893ec5ac3bae`。每侧各取 60 个未参与训练的本侧源 U 包，低郊区与低城区各有固定模拟观测。冻结识别器对同包原 Clean 判决作为无标签参照；无 TX 真值、目标读取或训练。

aligned reference 是原 Clean 乘模拟器为配对参考确定的单一复数单位相位；noise-free signal 是去除加性噪声的实收信号，仍含模拟接收作用、时移和 AGC。

| 数据集／场景 | 全局相位绝对值中位数（弧度） | aligned 与 Clean 一致包数 | noise-free 与 Clean 一致包数 | 原受扰与 Clean 一致包数 |
|---|---:|---:|---:|---:|
| lora／practical_low_suburban | 1.448 | 60／60 | 34／60 | 25／60 |
| lora／practical_low_urban | 1.354 | 60／60 | 30／60 | 16／60 |
| wisig／practical_low_suburban | 0.055 | 58／60 | 57／60 | 50／60 |
| wisig／practical_low_urban | 0.267 | 52／60 | 38／60 | 38／60 |

LoRa 在两个场景各 60／60 的纯相位对齐参考与 Clean 判决一致；WiSig 低郊区 58／60、低城区 52／60。该无标签小样本读出表明 WiSig 冻结识别器对部分包的全局相位变化敏感；观察不代表真实分类准确率，也不单独证明此前训练相位坐标造成的全部性能差距。原模型的接收作用相位头仅包含位置相关项，全局参考相位的显式参数值得在两侧共同验证。

N607 LoRa GPU7、WiSig GPU0；两侧输出核验各 60 源包和零真值／目标读取。逐包相对 Clean 的匹配计数和其他算子读出见 oracle.json。
