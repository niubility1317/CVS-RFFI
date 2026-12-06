from pathlib import Path


root = Path(__file__).parent
source = root.parent / '20261127-phase1-lora-raw8192-clean-margin-s2026113021-r01'
names = ('audit_native_source.py', 'inspect_native.py', 'measure_native_readout.py', 'score_by_transmitter.py',
         'time_native_source.py', 'write_formal_section.py', 'write_report.py')
for name in names:
    content = (source / name).read_text(encoding='utf-8')
    content = (content.replace(source.name, root.name)
               .replace('clean_anchor_native', 'chirp_context_native')
               .replace('rival_margin_native', 'stream_context_native')
               .replace('GEOMETRY_ARMS', 'STREAM_ARMS')
               .replace('同包 clean 表征', '逐 chirp 细化')
               .replace('同包与易混间隔', '整包连续细化')
               .replace('原生 clean 指纹间隔', '整包连续细化'))
    if name == 'audit_native_source.py':
        content = (content.replace('15000', '18000').replace("c['geometry_to_G']", "c['CE_to_stream']")
                   .replace("    assert p['clean_prototype_source_count']==2800\n", '')
                   .replace('relative_clean_geometry', 'continuous_stream').replace('(9 if task else 1)', '(8 if task else 1)'))
    if name == 'inspect_native.py':
        content = (content.replace("'geometry'", "'seam'").replace('heldout_geometry.py', 'seam_source.py')
                   .replace('heldout-geometry-source.json', 'seam-source.json')
                   .replace("out['views']['practical_low_urban']", "out['views']['practical_low_urban']"))
    if name == 'write_report.py':
        start = content.index("out+=['','## 真实梯度检查'")
        stop = content.index("out+=['','## 状态和产物'", start)
        content = content[:start] + """out+=['','## 真实梯度检查','',
       '各组以真实源 L_s 和 U_s 包确认原分类和伪标签梯度能进入恢复器，也单独核查新增输出层接收 E104 梯度。','']
out+=head('路径','有标签分类梯度范数','伪标签梯度范数','新增输出头的有标签分类梯度范数')
for arm in stages:
    q=a['smoke'][arm]
    out.append(cells(display[arm],*(f"{q[key]:.4f}" for key in ('CE_to_G','pseudo_CE_to_G','CE_to_stream'))))
seam_file=local/'seam-source.json'
if seam_file.is_file():
    seam=json.loads(seam_file.read_bytes())
    assert seam['n_packets']==300 and not seam['target_reads']
    assert all(q['registered_match'] for q in seam['views'].values())
    out+=['','## 固定权重的邻接信息消融','',
          '固定连续组的训练权重。仅在新增模块中切断 chirp 边界的邻域，原恢复网络保持同样的接收、跟踪及跨 chirp 机制。两份输出全部保存后才使用源域真值。','']
    out+=head('场景','连续判对','切断邻接判对','改对／改错／净增','差异 RMS 在 W24 中心','差异 RMS 在 W24 首尾')
    for view,label in zip(views, names, strict=True):
        q=seam['views'][view]
        out.append(cells(label,q['continuous_correct'],q['bounded_correct'],pc(q['paired']),
                         f"{q['center_relative_rms_p50']:.2%}",f"{q['edge_relative_rms_p50']:.2%}"))
    out+=['','[同权重邻接消融明细](/'+seam_file.as_posix()+')']
""" + content[stop:]
        content = content[:content.index("if a['state']['status']=='SOURCE_SCORED' and not a['state']['promote']:", content.index("ckpt="))] + content[content.index("(folder/'report.md').write_text"):]
        start = content.index("种子 2026113021")
        stop = content.index("','',", start)
        content = content[:start] + ("种子 2026113023，两组同父权重、各 18,000 步。每步分别读取 8 个 L_s 和 8 个 U_s 包。"
                                     "AdamW 学习率 4×10⁻⁵，余弦下限 2×10⁻⁶，梯度裁剪 1。"
                                     "训练阶段只读取合法源 IQ 和 L_s 真实标签。U_s 使用冻结 E104 在同包 clean 产生的伪标签。") + content[stop:]
        content = content.replace('物理 GPU 7 和 GPU 2', '预登记的两张 N607 物理 GPU')
    (root / name).write_text(content, encoding='utf-8')
