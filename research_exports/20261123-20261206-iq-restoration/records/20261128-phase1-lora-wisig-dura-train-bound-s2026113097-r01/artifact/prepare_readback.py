from pathlib import Path

root=Path('project:/local_artifacts/20261128-phase1-lora-wisig-dura-train-bound-s2026113097-r01')
old='20261128-phase1-lora-wisig-dura-complex-residual-s2026113081-r01'
prior=root.parent/old
run='20261128-phase1-lora-wisig-dura-train-bound-s2026113097-r01'
for filename in ('collect_results.py','finalize_run.py'):
    text=(prior/filename).read_text(encoding='utf-8').replace(old,run)
    text=(text.replace('complex_residual','train_bounded').replace('aligned_residual','post_bounded')
              .replace('独立复数修正','训练内限幅').replace('方向受限对照','仅推理限幅')
              .replace('Independent complex residual arm','Train-bounded reference arm'))
    if filename=='collect_results.py':
        left=text.index('    intro=')
        end=text.index('    result=',left)
        intro='''    intro=('两套数据共用两阶段增量 DURA 与方差控制。LoRa 的冻结参考是原生实增益，WiSig 是本域原 R69。'
           '参考由之前的源域筛查确定，两臂在同一数据集共享参考，推理规则不读取场景和来源标签。'
           '同一层级、相同随机初始化且末层为零，新增增量起步时正好是冻结参考。'
           '两臂均从合法 U_s IQ 独立扰动两次，每臂 4,800 步，每批 8 个源包。'
           '训练内限幅把冻结的相对方差权重和增量 RMS 约束纳入损失中的两阶段输出。匹配对照只在部署时应用。'
           '两臂部署使用完全相同的 3088 号冻结方差映射，低方差原样通过，超过上端点后相对冻结参考的新增 RMS 改动最高为实收包的 15%。'
           'LoRa 合法源训练 ID 25,198，WiSig 52,604，拟合未访问识别器、TX、V 或目标。\\n\\n'
           '两个数据集分别固定 LoRa b200_1 和 WiSig RX6 上 160 个新源 V 包，排除七轮旧面板的物理 ID。'
           '预测全部冻结后由独立 CPU 评分。WiSig 源 V 母集仍有历史曝光。\\n\\n')
'''
        text=text[:left]+intro+text[end:]
    (root/filename).write_text(text,encoding='utf-8')
template=(prior/'diagnose_complex_branch.py').read_text(encoding='utf-8')
body=template[:template.index('energy =')].replace(old,run)
body=body.replace('modes = screen.COMPLEX_MODES','modes = screen.TRAIN_BOUND_MODES')
body+="""
from experiments.pamf_lora_main.gain_dura_variance import load_curve, variance_weight, project_reference_increment
curve=load_curve(dict(rt,run_root=rt['train_bound_from']),dataset)
stats={}
with torch.no_grad():
    ref=iq('clean')
    for view in ('clean','practical_low_urban'):
        samples={name:[] for name in ('weight','reference_rms','train_bounded_proposal_rms','post_bounded_proposal_rms',
                                    'train_bounded_applied_rms','post_bounded_applied_rms')}
        waveform={name:[] for name in ('reference','train_bounded','post_bounded')}
        bypass={name:0 for name in modes[3:]}
        for raw, clean in zip(iq(view).split(4),ref.split(4),strict=True):
            scale=capture_scale(raw) if dataset=='lora' else 1.
            received,real_gain=stage_input(raw,scale)
            incoming=pair(received)
            context=dura.estimate_context(incoming)
            anchor=real_gain if dataset=='lora' else complex_iq(dura.stage_outputs(incoming,context)[0][-1])
            denominator=capture_scale(received).flatten()
            weight=variance_weight(received,context[2],curve)
            effective_anchor=received+weight[:,None]*(anchor-received)
            samples['weight'].extend(weight.tolist())
            samples['reference_rms'].extend(((effective_anchor-received).abs().square().mean(-1).sqrt()/denominator).tolist())
            waveform['reference'].extend(error(effective_anchor,clean).tolist())
            for name,gate in zip(modes[3:],stage,strict=True):
                proposed=gate(incoming,real_gain,context,dura.prior,reference=anchor)[-1]
                output=project_reference_increment(received,anchor,proposed,context[2],curve)
                samples[name+'_proposal_rms'].extend(((proposed-anchor).abs().square().mean(-1).sqrt()/denominator).tolist())
                samples[name+'_applied_rms'].extend(((output-effective_anchor).abs().square().mean(-1).sqrt()/denominator).tolist())
                waveform[name].extend(error(output,clean).tolist())
                bypass[name]+=int((output==received).all(-1).sum())
        stats[view]=dict(medians={k:float(np.median(v)) for k,v in samples.items()},
                         normalized_waveform_mse={k:float(np.mean(v)) for k,v in waveform.items()},
                         full_raw_bypass=bypass)
print(json.dumps(dict(dataset=dataset,n_per_view=24,source_truth_reads=0,F_reads=0,target_reads=0,
                      stats=stats),indent=2))
"""
(root/'diagnose_anchor.py').write_text(body,encoding='utf-8')
