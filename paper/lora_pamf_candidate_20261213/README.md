# LoRa 论文正式候选

PAMF 使用 full_lr_strong_sat，233,633 参数。每个种子从零训练 112 轮，选择源验证最优的 E112。L 的同包星地交叉熵权重为 0.68。无恢复器。论文对比为固定接收机划分上三个种子的均值与样本标准差。六景按场景等权。模型版本在已公开的测试结果后指定。

候选运行 20261213-phase1-lora-pamf18-sat-m3-r02。未增强配对消融 20261213-phase1-lora-pamf18-direct-m3-r01，见 [配对汇总](ablation.csv)。其他对照沿用 20261213-phase1-lora-five-direct-m15-r01 和 20261213-phase1-lora-star-direct-m3-r01。历史数据保留。方法间的增强和输入适配存在差异。

主文可使用 lora_direct.tex、lora_conditions.tex 和 results_en.tex，补充材料可使用 lora_seed_variation.tex。PDF 图片与 TeX 文件放在同一目录，使用 graphicx 与 amsmath。preview.pdf 为 IEEE 预览。plot_lora.py 从同目录 CSV 重绘。
