from pathlib import Path

root=Path('project:/local_artifacts/20261128-phase1-lora-wisig-dura-complex-residual-s2026113081-r01')
old='20261128-phase1-lora-wisig-gain-dura-paired-detail-s2026113071-r01'
prior=root.parent/old
run='20261128-phase1-lora-wisig-dura-complex-residual-s2026113081-r01'
old_remote='n607-project:/runs/'+old
new_remote='n607-project:/runs/20261128-phase1-lora-wisig-dura-complex-residual-s2026113081-r01'
old_report='project:/automation_reports/CV-SincNet/'+old
new_report='project:/automation_reports/CV-SincNet/20261128-phase1-lora-wisig-dura-complex-residual-s2026113081-r01'
for filename in ('collect_results.py','finalize_run.py'):
    text=(prior/filename).read_text(encoding='utf-8').replace(old,run)
    text=(text.replace('paired_detail','complex_residual').replace('matched_waveform','aligned_residual')
              .replace('双扰动细节','独立复数修正').replace('匹配波形损失','方向受限对照').replace('3200','4800')
              .replace('Primary paired-detail arm','Independent complex residual arm'))
    if filename=='collect_results.py':
        left=text.index("    intro=")
        end=text.index("    result=",left)
        intro='''    intro=('两套数据使用相同的两阶段 DURA、时频修正支路和训练方式，使用各自合法冻结专家。'
           '每一阶段根据当前 IQ、两个专家、当前恢复和接收端估计的信道创新生成复数修正，'
           '在 RMS 限幅后进入两步加权 CG。方向受限对照具有相同层数、参数和初始化，'
           '只把新增修正投影到原两个先验差分的实方向。两臂均以波形项和 Clean 锚定的同包双扰动细节项训练。'
           '每臂固定 4,800 步，每批 8 个物理包、每包两次独立扰动。'
           'LoRa 25,198 和 WiSig 52,604 个合法源训练 ID，拟合未读取识别器、TX 真值、V 或目标。\\n\\n'
           'LoRa b200_1 和 WiSig 物理 RX4 各固定 160 个新源 V 物理包，两景配对，排除五轮历史面板的物理 ID。'
           'WiSig 相同 1,800 包母集有历史曝光。两套冻结预测全部完成后才由独立 CPU 评分。\\n\\n')
'''
        text=text[:left]+intro+text[end:]
        text=text.replace('每条门控','每条融合支路')
    (root/filename).write_text(text,encoding='utf-8')

base=root.parent/'20261128-phase1-lora-wisig-gain-dura-stages-s2026113067-r01'/'diagnose_gates.py'
template=base.read_text(encoding='utf-8')
body=template[:template.index('gate_summary =')].replace('20261128-phase1-lora-wisig-gain-dura-stages-s2026113067-r01',run)
body=body.replace('modes = screen.STAGE_MODES','modes = screen.COMPLEX_MODES')
body+="""
energy = {name:[[],[]] for name in modes[3:]}
errors = {name:[] for name in modes}
with torch.no_grad():
    received, clean = iq('practical_low_urban'), iq('clean')
    for y, ref in zip(received.split(4), clean.split(4), strict=True):
        scale = capture_scale(y) if dataset == 'lora' else 1.
        inc, real_gain = stage_input(y, scale)
        rx = pair(inc)
        context = dura.estimate_context(rx)
        waves = [inc, complex_iq(dura.stage_outputs(rx, context)[0][-1]), real_gain]
        for name, gate in zip(modes[3:],stage,strict=True):
            observed = []

            def trace(module, args, correction):
                axis = args[-1]
                span = (correction * axis.conj()).real / axis.abs().square().clamp_min(1e-16) * axis
                total = correction.abs().square().sum(-1)
                orthogonal = (correction-span).abs().square().sum(-1)
                share = (orthogonal/total.clamp_min(1e-20)).tolist()
                rms = (correction.abs().square().mean(-1).sqrt()/capture_scale(inc).flatten()).tolist()
                observed.append(list(zip(share,rms,strict=True)))

            hook = gate.correction.register_forward_hook(trace)
            waves.append(gate(rx, real_gain, context, dura.prior)[-1])
            hook.remove()
            for stage_i, row in enumerate(observed):
                energy[name][stage_i].extend(row)
        for name, wave in zip(modes,waves,strict=True):
            errors[name].extend(error(wave,ref).tolist())
out = {name:[dict(orthogonal_share=float(np.mean([v[0] for v in row])),
                  correction_rms_relative_to_observation=float(np.mean([v[1] for v in row])))
             for row in stages] for name,stages in energy.items()}
print(json.dumps(dict(dataset=dataset, source_V_n=24, target_reads=0, F_reads=0, TX_reads=0,
                      scope='Fixed first 24 frozen paired source packets; no truth, no classifier',
                      residual_direction=out,
                      waveform_error={k:float(np.mean(values)) for k,values in errors.items()}),indent=2))
"""
(root/'diagnose_complex_branch.py').write_text(body,encoding='utf-8')
