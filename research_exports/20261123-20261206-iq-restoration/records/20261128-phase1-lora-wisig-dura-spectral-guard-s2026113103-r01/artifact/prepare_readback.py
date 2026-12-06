from pathlib import Path

root=Path('project:/local_artifacts/20261128-phase1-lora-wisig-dura-spectral-guard-s2026113103-r01')
old='20261128-phase1-lora-wisig-dura-train-bound-s2026113097-r01'
prior=root.parent/old
run='20261128-phase1-lora-wisig-dura-spectral-guard-s2026113103-r01'
for filename in ('collect_results.py','finalize_run.py'):
    text=(prior/filename).read_text(encoding='utf-8').replace(old,run)
    text=(text.replace('train_bounded','spectral_guard').replace('post_bounded','packet_guard')
              .replace('训练内限幅','弱频保护').replace('仅推理限幅','全包限幅')
              .replace('Train-bounded reference arm','Weak-frequency guard arm').replace('Both source fits','Both frozen source readouts'))
    if filename=='collect_results.py':
        text='\n'.join(line for line in text.split('\n') if not ("'fit-lora':" in line or "'fit-wisig':" in line))
        a=text.index('        fit=read')
        b=text.index("        assert read(f'{key}/complete.json')",a)
        text=text[:a]+text[b:]
        left=text.index('        resources.append(f"- {name} 每条')
        end=text.index('    intro=',left)
        text=text[:left]+'''        resources.append(f"- {name} 固定上下文后的两阶段 B1 中位时延为 "
                         f"{times['spectral_guard']['median_ms']:.2f} ms 和 {times['packet_guard']['median_ms']:.2f} ms。"
                         "本轮没有训练成本或新增参数。")
'''+text[end:]
        left=text.index('    intro=')
        end=text.index('    result=',left)
        text=text[:left]+'''    intro=('两条读出共用 3097 号训练内限幅的冻结权重和 3088 号源域方差曲线，均使用相同冻结本域参考。'
           '每包生成一次恢复提案，两条读出只改变投影。候选把八块参考频谱中低于或等于每包幅度中位数的频点'
           '新增复数修正限制在参考幅度的 30%，再应用同样的方差旁路和全包 RMS 上限。'
           '本轮只读取已冻结权重，未重新训练、校准或读取目标。\\n\\n'
           'LoRa b200_1 和 WiSig RX8 各 160 个新源 V 物理包，排除八轮旧面板。'
           'WiSig 同一个源 V 母集包含历史已曝光的样本。两套预测全部冻结后由独立 CPU 评分。\\n\\n')
'''+text[end:]
    (root/filename).write_text(text,encoding='utf-8')

template=(prior/'diagnose_spectral_edits.py').read_text(encoding='utf-8')
text=template.replace(old,run).replace('modes = screen.TRAIN_BOUND_MODES','modes = screen.SPECTRAL_MODES')
text=text.replace("stage = fitted.load_gates(rt,dataset,'cpu')",
                  "stage = fitted.load_gates(dict(rt,run_root=rt['spectral_from']),dataset,'cpu')[0]")
text=text.replace("from experiments.pamf_lora_main.gain_dura_variance import load_curve, variance_weight, project_reference_increment",
                  "from experiments.pamf_lora_main.gain_dura_variance import load_curve, variance_weight, project_reference_increment, protect_weak_spectrum")
text=text.replace("        for name,gate in zip(modes[3:],stage,strict=True):\n            proposed=gate(incoming,real_gain,context,dura.prior,reference=anchor)[-1]",
                  "        shared=stage(incoming,real_gain,context,dura.prior,reference=anchor)[-1]\n"
                  "        for name,proposed in zip(modes[3:],(protect_weak_spectrum(anchor,shared),shared),strict=True):")
(root/'diagnose_spectral_guard.py').write_text(text,encoding='utf-8')
