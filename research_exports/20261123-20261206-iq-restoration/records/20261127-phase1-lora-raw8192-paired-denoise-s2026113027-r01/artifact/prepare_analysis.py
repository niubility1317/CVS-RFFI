from pathlib import Path


root = Path(__file__).parent
prior = root.parent/'20261127-phase1-lora-raw8192-stream-context-s2026113023-r01'
names = ('audit_native_source.py','inspect_native.py','measure_native_readout.py','score_by_transmitter.py',
         'time_native_source.py','write_formal_section.py','write_report.py')
for name in names:
    t = (prior/name).read_text(encoding='utf-8').replace(prior.name,root.name)
    t = (t.replace('chirp_context_native','clean_mean_native').replace('stream_context_native','shared_action_native')
         .replace('STREAM_ARMS','PAIR_ARMS').replace('逐 chirp 细化','原始均值参照')
         .replace('整包连续细化','同信道参照'))
    if name=='audit_native_source.py':
        t = (t.replace('18000','20000').replace('CE_to_stream','pair_to_coarse')
             .replace('continuous_stream','same_action_witness').replace('(8 if task else 1)','(9 if task else 1)'))
        t = t.replace("assert len({p['strong_exposures'] for p in proofs.values()})==1",
                      "assert len({p['strong_exposures'] for p in proofs.values()})==1\n"
                      "assert len({p['generic_action_exposures'] for p in proofs.values()})==1")
    if name=='inspect_native.py':
        t = (t.replace("'seam'","'alignment'").replace('seam_source.py','noise_alignment.py')
             .replace('seam-source.json','alignment-source.json'))
    if name=='write_report.py':
        t = t.replace('2026113023','2026113027').replace('各 18,000 步。','各 20,000 步。')
        lo, hi = t.index("out+=['','## 真实梯度检查'"),t.index("out+=['','## 状态和产物'")
        t = t[:lo]+"""out+=['','## 真实梯度检查','',
       '真标签分类和 U_s 伪标签梯度进入第二阶段，配对误差进入第一阶段。首个真实源批次检查确认第二阶段的 E104 分类损失对第一阶段的梯度为零。','']
out+=head('路径','有标签分类梯度范数','伪标签梯度范数','第一阶段配对梯度范数')
for arm in stages:
    q=a['smoke'][arm]
    out.append(cells(display[arm],*(f"{q[key]:.4f}" for key in ('CE_to_G','pseudo_CE_to_G','pair_to_coarse'))))
q=a['proof'][candidate]
out+=['',f"每组有 {q['strong_exposures']:,} 次强噪声抽样和 {q['generic_action_exposures']:,} 次通用信道作用抽样。"]
alignment_file=local/'alignment-source.json'
if alignment_file.is_file():
    alignment=json.loads(alignment_file.read_bytes())
    assert alignment['n_packets']==300 and not alignment['target_reads']
    assert all(q['final_parity'] for data in alignment['views'].values() for q in data.values())
    out+=['','## 冻结后识别与扣噪方向','',
          '同一批源 V 波形，分别固定第一阶段和最终读出的 E104 预测。精确新增噪声仅用于在 W24 中心线性读出上测量修正。两阶段的实际前向只有实收 IQ。下表中方向与相对 RMS 为 300 个包的中位数。','']
    out+=head('路径','阶段','低城区正确数','修正方向余弦','噪声平行分量','噪声正交分量','剩余相对噪声 RMS')
    for arm in stages:
        q=alignment['views'][views[-1]][arm]
        for stage, values in enumerate(q['levels'][1]):
            out.append(cells(display[arm],stage+1,q['correct_by_stage'][stage],*(f'{x:.4f}' for x in values[1:])))
    out+=['','[七景逐阶段结果](alignment-source.json) · [诊断代码](noise_alignment.py)']
"""+t[hi:]
        lower=t.index("if a['state']['status']=='SOURCE_SCORED' and not a['state']['promote']:",t.index("ckpt="))
        t=t[:lower]+t[t.index("(folder/'report.md').write_text"):]
    (root/name).write_text(t,encoding='utf-8')
