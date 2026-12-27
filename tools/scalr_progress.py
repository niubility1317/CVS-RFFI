"""Build a cross-run reading guide from committed, independently scored development summaries."""
import csv
import json
from pathlib import Path

RUNS = (
    ('R18','shared','stable','类内残差与历史分差'),
    ('R19','transfer','continual','身份方向保护与校准'),
    ('R20','local','local_full','多分支局部判别'),
    ('R21','cold','contrast','零旧类支持'),
    ('R22','cohort','cohort','分批双向代价'),
    ('R23','resample','resample','逐条删样本可靠性'),
    ('R24','admission','admission','统一初始判别与准入'),
    ('R25','pressure','pressure','双向误判修正'),
    ('R27','quality','quality','类内可靠性与加权协方差'),
    ('R28','wave','wave','波形投影与共享白化'),
    ('R30','frontier','frontier','原观测保持与接纳联合约束'),
    ('R31','prefix','prefix','历史身份排名保持'),
    ('R34','quantile','quantile','按身份组估计保持与接纳分差'),
    ('R36','survival','survival','按新增数量分配旧类风险'),
    ('R38','relative','relative','候选相对置信度'),
    ('R40','modulate','modulate','有界历史置信度调制'),
    ('R43','spectral','spectral','邻频相位与局部幅度'),
    ('R46','guard','guard','历史首选一致性保护'),
    ('R48','subband','subband','局部频带投影与稳定准入'),
    ('R50','witness','witness','高阶投影与双向核对'),
    ('R52','cycle','cycle','延迟相位与旧类核对'),
    ('R54','coherent','coherent','多延迟联合判别'),
    ('R57','endorse','endorse','旧类双重核对'),
    ('R60','periodic','periodic','支持盲估周期'),
    ('R64','revision','revision','初始判断变化保护'),
    ('R68','quorum','quorum','近邻重排与三路核对'),
    ('R70','rephase','rephase','共享相位残差与旧类纠错'),
    ('R72','exchange','exchange','双映射融合与原型距离'),
    ('R74','concord','concord','四视图原型与分组竞争'),
    ('R76','prism','prism','PAMF 七路表示与双空间判断'),
    ('R78','renew','renew','双相位与 PAMF 分支重排'),
    ('R80','accord','accord','旧类候选确认与互补重排'),
    ('R82','reconcile','reconcile','原判保护与相位竞争'),
    ('R84','contrast','contrast','PAMF 投影差值与等距原型'),
    ('R86','align','align','多分支判别与等距标签对齐'),
    ('R88','neighbor','neighbor','同条支持近邻与相位去重'),
)


def records(root, key, number):
    day = '20261227' if key in ('quorum','rephase','exchange','concord','prism','renew','accord','reconcile','contrast','align','neighbor') else '20261226'
    rid = f'{day}-phase2-scalr-{key}-mix03-s2026092701-{number.lower()}'
    folder = root/'automation_reports/CV-SincNet'/rid
    summary = folder/'results/summary.csv'
    if not summary.exists():
        return None
    with summary.open(encoding='utf-8-sig') as f:
        rows = {(r['path'],r['arm'],int(r['n'])):r for r in csv.DictReader(f)}
    scores = json.loads((folder/'results/verdict.json').read_text(encoding='utf-8'))
    return rid,rows,scores


def independent_rows(root):
    panel = [
        ('R33','R31','20261226-phase2-scalr-confirm-prefix-mix06-s2026092704-r33'),
        ('R35','R34','20261226-phase2-scalr-confirm-quantile-mix07-s2026092703-r35'),
        ('R37','R36','20261226-phase2-scalr-confirm-survival-mix08-s2026092702-r37'),
        ('R39','R38','20261226-phase2-scalr-confirm-relative-mix01-s2026092702-r39'),
        ('R41','R40','20261226-phase2-scalr-confirm-modulate-mix02-s2026092703-r41'),
        ('R44','R43','20261226-phase2-scalr-confirm-spectral-mix04-s2026092704-r44'),
        ('R47','R46','20261226-phase2-scalr-confirm-guard-mix05-s2026092702-r47'),
        ('R49','R48','20261226-phase2-scalr-confirm-subband-mix06-s2026092703-r49'),
        ('R51','R50','20261226-phase2-scalr-confirmwitness-mix07-s2026092704-r51'),
        ('R53','R52','20261226-phase2-scalr-confirm-cycle-mix08-s2026092703-r53'),
        ('R55','R54','20261226-phase2-scalr-coherent-mix08-s2026092703-r55'),
        ('R56','R54','20261226-phase2-scalr-confirm-coherent-mix01-s2026092704-r56'),
        ('R58','R57','20261226-phase2-scalr-endorse-mix08-s2026092703-r58'),
        ('R59','R57','20261226-phase2-scalr-endorse-mix01-s2026092704-r59'),
        ('R61','R60','20261226-phase2-scalr-periodic-mix08-s2026092703-r61'),
        ('R62','R60','20261226-phase2-scalr-periodic-mix01-s2026092704-r62'),
        ('R63','R60','20261226-phase2-scalr-periodic-mix02-s2026092702-r63'),
        ('R65','R64','20261226-phase2-scalr-revision-mix08-s2026092703-r65'),
        ('R66','R64','20261226-phase2-scalr-revision-mix01-s2026092704-r66'),
        ('R67','R64','20261226-phase2-scalr-revision-mix02-s2026092702-r67'),
        ('R69','R68','20261227-phase2-scalr-quorum-mix02-s2026092702-r69'),
        ('R71','R70','20261227-phase2-scalr-rephase-mix02-s2026092702-r71'),
        ('R89','R88','20261227-phase2-scalr-neighbor-mix02-s2026092702-r89'),
        ('R87','R86','20261227-phase2-scalr-align-mix02-s2026092702-r87'),
        ('R83','R82','20261227-phase2-scalr-reconcile-mix02-s2026092702-r83'),
        ('R81','R80','20261227-phase2-scalr-accord-mix02-s2026092702-r81'),
        ('R75','R74','20261227-phase2-scalr-concord-mix02-s2026092702-r75'),
        ('R73','R72','20261227-phase2-scalr-exchange-mix02-s2026092702-r73'),
    ]
    lines = ['## 各轮预登记主版的原观测复验',
             '复验按面板分别判定。各面板接收机、任务或模型种子不同，部分物理记录重合。表内增益只相对同一行的匹配对照计算，跨行比较仅供描述。分数与保持率用百分数，差值和损失用百分点。',
             '|复验|主版|单元|H|对 R42|对 R13|旧类损失|原旧最低保持|历史新增最低保持|最差本批差|留出旧类差|本批域差|P0|',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for tag,method,rid in panel:
        folder = root/'automation_reports/CV-SincNet'/rid
        if not (folder/'results/verdict.json').exists():
            continue
        v = json.loads((folder/'results/verdict.json').read_text(encoding='utf-8'))['S0Q0']
        cells = len(json.loads((folder/'experiment.json').read_text(encoding='utf-8'))['rows'])
        deficits = [name for name,failed in (
            ('对 R42',v['gain42']<1),('对 R13',v['gain13']<=0),('本批',min(v['batch'])<-.5),
            ('损失',v['loss']>8),('原旧保持',min(v['old'])<95),('历史保持',min(v['historical'])<90))
                    if failed]
        if bool(deficits)==v['P0']:
            raise ValueError(f'Inconsistent P0 decision in {rid}')
        ref = '../automation_reports/CV-SincNet/'+rid
        status = '未过'+'、'.join(deficits) if deficits else '通过'
        lines.append(f'|[{tag}]({ref}/report.md)|[{method}]({ref}/comparison.html)|{cells}|{v["H"]:.3f}|'
                     f'{v["gain42"]:+.3f}|{v["gain13"]:+.3f}|{v["loss"]:.3f}|{min(v["old"]):.3f}|'
                     f'{min(v["historical"]):.3f}|{min(v["batch"]):+.3f}|{v["heldout"]:+.3f}|'
                     f'{v["heldout_batch"]:+.3f}|{status}|')
    lines.append('最后两列为等分类预算的身份留出消融。R70 重做相位残差模板与尺度的身份排除。R60 起使用身份排除后的共享周期估计，R64 沿用相同映射消融。R55 和 R56 用多延迟相位与乘积核，R58 和 R59 复用各自对应的同核留出对照，R53 使用局部频带与延迟相位，R51 使用高阶局部频带，R49 使用局部频带投影，R44 和 R47 使用邻频相位和局部谱幅度，R33 至 R41 使用时域和全谱幅度。旧类对照只使用未被留出的旧身份估计扰动，联合对照另加入新身份。各折的分类拟合仍使用全部在册支持。')
    return lines


def neighbor_rows(root):
    if __package__:
        from .scalr_exchange_report import analyze
    else:
        from scalr_exchange_report import analyze
    tasks=[('R88','开发','20261227-phase2-scalr-neighbor-mix03-s2026092701-r88'),('R89','复验','20261227-phase2-scalr-neighbor-mix02-s2026092702-r89')]
    parts=['## 同条支持近邻与相位去重',
           '[交互结果及损失分解](SCALR_NEIGHBOR_20261227.html) · [单条预测和距离接口](SCALR_REGISTRATION_20261226.md#r88-同条支持近邻与相位去重) · [逐身份与接收机剔除](SCALR_NEIGHBOR_OMISSION_20261227.csv)',
           'R89 在 P02、P03 两池五台接收机上通过 P0。相对同条件 R86，R88 的旧类提高 0.090 个百分点、新类下降 0.025、H 提高 0.025、宏 F1 提高 0.038。旧类损失由 4.291 降到 4.202 个百分点。10 个单元中，9 个旧类提高、3 个新类提高，5 个 H 提高。逐台移去一台接收机，旧类仍提高至少 0.075 个百分点，H 最小差为 −0.021。保留 R86 作为均衡参照，R88 作为偏向旧类保护的候选。',
           'R88 在 P01 两台开发接收机上通过 P0。相对 R86，原旧类、新类、H 分别提高 0.097、0.060、0.080 个百分点，旧类损失降为 2.001 个百分点。原旧多对 21 条，历史新增少对 2 条，本批净变化为 0，累计净多判对 19 条。宏召回逐身份等权，与按物理记录计数的方向可能不同。两台接收机的新增宏召回分别变化 +0.178、−0.057 个百分点，最弱身份的平均召回下降 0.345 个百分点。R89 使用同一冻结方法。',
           'R88 保留 R86 主干，将原始频带核与七路 PAMF 表征在同一条支持上相乘，按类别找出局部最近样本。用共享相位核对该证据是否已进入决策。冻结 PAMF 识别器和原分类头，每类五条支持，全部已注册类直接竞争，拒识关闭，未运行 DURA。',
           '|任务|方法|首批原旧保持 %|末轮旧类 %|新类 %|H %|宏 F1 %|旧类损失（百分点）|',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    notes=[]
    distances=[]
    with (root/'docs/SCALR_NEIGHBOR_OMISSION_20261227.csv').open(encoding='utf8') as f:
        omit=list(csv.DictReader(f))
    for tag,title,rid in tasks:
        path=root/'automation_reports/CV-SincNet'/rid
        stages=analyze(path,'neighbor')
        d=stages[20]
        link='../automation_reports/CV-SincNet/'+rid
        v=json.loads((path/'results/verdict.json').read_text(encoding='utf8'))['S0Q0']
        for k,name in [('rephase','R70'),('accord','R80'),('align','R86'),('neighbor_rank','仅重排'),
                       ('neighbor_gate','仅竞争'),('neighbor_free','关闭相位去重'),('neighbor_static','局部仅旧相位'),('neighbor','R88')]:
            first=stages[5]['stability'][k][0]
            vals='|'.join(f'{d["table"][k][m]:.3f}' for m in ('old','new','H','f1','loss'))
            parts.append(f'|[{tag} {title}]({link}/report.md)|{name}|{first:.3f}|{vals}|')
        a=d['table']['neighbor']
        u=d['units']
        better=[sum(t['neighbor'][k]>t['align'][k] for t in u.values()) for k in ('old','new','H')]
        good=sum(t['neighbor']['loss']<=5 for t in u.values())
        diff='、'.join(f'{v["delta86"][k]:+.3f}' for k in ('old','new','H'))
        drop=[r for r in omit if r['run']==rid and r['method']=='align' and r['n']=='20']
        floor=[min(float(r[k]) for r in drop if r['contrast']==scope)
               for k,scope in [('old','omit_old'),('new','omit_new'),('H','omit_rx')]]
        low='、'.join(f'{b:+.3f}' for b in floor)
        with (path/'results/paired.csv').open(encoding='utf8') as f:
            rows=[r for r in csv.DictReader(f) if r['arm']=='neighbor' and r['ref']=='align' and r['n']=='20']
        wins,losses=[sum(int(r[k]) for r in rows) for k in ('wins','losses')]
        notes.extend([f'{tag} 对 R86 的旧类、新类和 H 差为 {diff} 个百分点，分别有 {better[0]}、{better[1]}、{better[2]} 个单元提升。'
                      f'{good}/{len(u)} 个单元的旧类损失不超过 5 个百分点。按记录计纠正 {wins} 次、误改 {losses} 次，净变化 {wins-losses:+d} 次。'
                      f'逐次移去一个旧身份、一个新身份、一台接收机时，三项对应的最小差为 {low} 个百分点。',
                      f'{tag} 的原旧类起点为 {a["B"]:.3f}%，只在组内判别为 {a["R"]:.3f}%，跨组挤出 {a["displacement"]:.3f} 个百分点。'
                      f'排除被测身份的辅助共享估计增益为 {v["heldout"]:+.3f} 个百分点，完整算法共享相位的排名贡献 {d["attr"]["R88"]["rank"]:+.3f}、组别贡献 {d["attr"]["R88"]["gate"]:+.3f}，'
                      f'净贡献 {d["attr"]["R88"]["net"]:+.3f} 个百分点。两个对照中的分类器、支持排除条件与竞争方式不同。'])
        notes.append(f'{tag} 上，额外做身份排除的等权局部检索对照，旧类召回变化 {v["local_heldout"]:+.3f}、最后一批变化 {v["local_added"]:+.3f} 个百分点。'
                     f'只切换局部相位估计时，完整方法的旧类差 {d["attr"]["shared_local"]["net"]:+.3f} 个百分点。'
                     f'相位去重相对不做去重的旧类差 {d["attr"]["phase_guard"]["net"]:+.3f} 个百分点。')
        for group,label in [('all','全部'),('old','原旧'),('new','累计新增')]:
            for key,desc in [('combined','四视图'),('simplex','等距标签'),('joint_neighbor','同条近邻')]:
                x=d['geom'][group][key]
                distances.append(f'|{tag} {label}|{desc}|{x["nearest"]:.3f}|{x["relative_gap"]:.5f}|{x["q10"]:.5f}|{x["agreement"]:.3f}|')
    parts.extend(notes)
    parts.extend(['### 三种已知类距离的比较',
                  '同条近邻距离基于最大联合相似度，等距标签和四视图原型保留独立接口。距离小者优先，相对间隔为最近异类距离减本类距离再除以两者之和。P10 是逐类下十分位再按单元与身份等权平均。已知类分类与开集拒识分开评测，本表只涉及已知类。',
                  '|任务与身份组|距离|最近原型召回 %|平均相对间隔|P10|与分类一致 %|','|---|---|---:|---:|---:|---:|',*distances,
                  'R89 的原六类多对 97 次、历史新增少对 116 次、本批多对 30 次。262,664 次预测净多对 11 次。P02 的 7-14 和 7-7 旧类损失为 5.076 和 6.497 个百分点，仍超过目标。联合近邻的最近类召回为 59.463%，低于等距原型的 72.498%，仅保留补充距离。辅助核岭、独立局部相位检索、完整 R88 的共享相位增益分别为 4.730、2.772、0.029 个百分点。相较 R86 的整体变化与相位本身的边际变化分别报告。',
                  'P01 上分开检验局部与全算法。固定等权七路与支持标签，排除被测旧身份参与相位估计，局部旧类从 58.999% 到 63.105%。但仅将完整算法中局部检索的相位模板由仅旧估计改成联合估计，旧类召回变化 −0.015 个百分点。完整相位对照变化 +0.057 个百分点。局部辅助增益未按相同比例进入主决策。联合近邻距离只作补充，其最近类命中 62.920%，主分类、四视图和等距标签输出仍独立保留。已同步修正 R84 和 R86 交互页中因展示基线指向当前方法而错误显示的零差值，复核每个阶段的卡片与单元表，原始评分保持不变。',
                  '### 支持集回放和泛用性',
                  'P01 两台接收机的 260 条支持用于开发，各轮换重复这些物理记录。每类留一条测试，三条拟合时再排除一条，轮换新增类顺序。1 至 30 组里，相对 R86，三条拟合时末轮旧类、新类净增 13、14 次，四条拟合时净增 7、14 次。31 至 36 组属于既有轮换。冻结后 37 至 42 组，三条拟合旧类多对 1 次、新类多对 2 次，四条拟合旧类多对 3 次、新类少对 1 次。四条拟合的新类变化为 2 组改善、1 组持平、3 组下降，保留这一不稳定性。两个池共享接收机，正式面板曾用于历史评估。本轮按预先固定的算法和判据执行，无查询拟合或按身份调参。',
                  '[回放记录](SCALR_NEIGHBOR_STRESS_20261227.csv) · [标签重排](SCALR_NEIGHBOR_PERMUTATION_20261227.csv)。两台接收机四个前缀同步重排支持、类标签和冻结头列，590 次前缀内判别的首选均保持，最大绝对分差约 2.28×10⁻¹¹。该检查仅验证编号置换性质。'])
    parts.extend(['### 跨接收机和历史批表现',
                  '每行汇总一台接收机，同一接收机跨支持池等权。旧类损失为同一方法六类起点减末轮旧类召回，差值均相对同输入的 R86，单位为百分点。历史批是先前注册的十个新类，本批是末轮注册的十个新类。',
                  '|任务|接收机|池数|旧类损失|旧类差|历史批差|本批差|全部新类差|H 差|',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    for tag,_,rid in tasks:
        with (root/'automation_reports/CV-SincNet'/rid/'results/units.csv').open(encoding='utf8') as f:
            cells={(r['pool'],r['rx'],r['arm']):r for r in csv.DictReader(f)
                   if r['n']=='20' and r['arm'] in ('neighbor','align')}
        for rx in sorted({r for _,r,_ in cells}):
            pools=sorted({p for p,r,_ in cells if r==rx})
            def avg_cell(key,name):
                return sum(float(cells[p,rx,name][key]) for p in pools)/len(pools)
            loss=avg_cell('loss','neighbor')
            differences=[avg_cell(m,'neighbor')-avg_cell(m,'align') for m in ('old','historical','added','new','H')]
            parts.append(f'|{tag}|{rx}|{len(pools)}|{loss:.3f}|'+'|'.join(f'{v:+.3f}' for v in differences)+'|')
    parts.extend(['### 新增支持的数量与身份覆盖',
                  '以下是 P01 的支持集诊断。分类固定使用 26 个身份、每类四条支持。每折只在估计相位时剔除三个受评旧身份，保留 12 条其他旧类支持。给域估计再加 20 条新类支持，在 5×4、10×2、20×1 三种分配间比较。每种都切成四个互不交叠的 20 条子集，一轮恰好覆盖同一批 80 条样本。只在相同旧身份留出记录上评分。七路 PAMF 固定等权，分数用相位条件近邻，未读取正式查询。',
                  '[等预算明细](SCALR_NEIGHBOR_DIVERSITY_20261227.csv)比较固定旧类原宽度与各自重新估计，表中两台接收机的差值取重新估计的结果。两种身份分配同一列使用相同的分类支持。一个身份只有一条支持时，该身份可帮助估计模板，无法贡献同类样本对。',
                  '|额外域估计支持|固定旧宽度召回 %|重新估计召回 %|1-1 差|14-7 差|',
                  '|---|---:|---:|---:|---:|'])
    with (root/'docs/SCALR_NEIGHBOR_DIVERSITY_20261227.csv').open(encoding='utf8') as f:
        diversity=list(csv.DictReader(f))
    def measured(items,design,scale,rx=None):
        selected=[x for x in items if x['design']==design and x['scale']==scale and (rx is None or x['rx']==rx)]
        return 100*sum(int(x['hits']) for x in selected)/sum(int(x['count']) for x in selected)
    for code,desc in [('none','无'),('5x4','5×4'),('10x2','10×2'),('20x1','20×1'),('all','20×4')]:
        first,second=[measured(diversity,code,m) for m in ('fixed','estimated')]
        a,b=[measured(diversity,code,'estimated',rx)-measured(diversity,'none','estimated',rx)
             for rx in ('1-1','14-7')]
        parts.append(f'|{desc}|{first:.3f}|{second:.3f}|{a:+.3f}|{b:+.3f}|')
    parts.extend(['20×1 比 5×4 高 0.208 个百分点，约相差 3 次判别，身份覆盖收益呈非单调变化。两台接收机在各 20 条方案中的方向相反。使用 80 条时，保留原旧映射下估得的数值宽度，联合模板达到 63.056%。以下另行划分可用于估计宽度的同类对，每个模板下都重新计算这些对的相位弦长，因此和固定数值宽度的结果不同。',
                  '### 拆分模板与宽度',
                  '[交叉实验](SCALR_NEIGHBOR_FACTORIAL_20261227.csv)在模板与类内宽度中分别决定是否加入 80 条新类支持。旧身份的同类对为 18 对，联合后为 138 对。每行重复留出的旧类判别为 360 次，来自同一批 60 条旧类物理记录，轮换 37 至 42。在前述回放后进行探索性分析，未改变 R88。',
                  '|相位模板|宽度样本对|旧类召回 %|纠正|误改|1-1 差|14-7 差|',
                  '|---|---|---:|---:|---:|---:|---:|'])
    with (root/'docs/SCALR_NEIGHBOR_FACTORIAL_20261227.csv').open(encoding='utf8') as f:
        factorial=list(csv.DictReader(f))
    for model,desc in [('none','仅旧'),('all','联合')]:
        for scale,title in [('old','仅旧'),('pooled','联合')]:
            chosen=[x for x in factorial if x['design']==model and x['scale']==scale]
            fixed,broken=[sum(int(r[k]) for r in chosen) for k in ('repaired','broken')]
            a,b=[measured(factorial,model,scale,rx)-measured(factorial,'none','old',rx)
                 for rx in ('1-1','14-7')]
            parts.append(f'|{desc}|{title}|{measured(factorial,model,scale):.3f}|{fixed}|{broken}|{a:+.3f}|{b:+.3f}|')
    parts.extend(['只让宽度使用新增支持，与只让相位模板使用新增支持的净收益均为 2.222 个百分点。前者纠正 10 次、误改 2 次，两个接收机均净增 4 次。后者纠正 30 次、误改 22 次，两个接收机净变化分别为 −5 和 +13 次。两项同时使用为 +2.778 个百分点，比单项相加低 1.667 个百分点。下一步值得检验的是让宽度先适应、用独立支持的稳定性控制模板更新。该推断仍需更多接收机验证。'])
    parts.extend(['### 完整注册中的模板和宽度',
                  '把同一问题放回 R88 全流程，只在联合支路中改变相位估计。分类标签、白化协方差的可用支持数以及仅旧辅助支路保持一致。每步重算频偏对齐、核岭、白化空间、标签嵌入和近邻，再由上一步实际分数继续。下表为末轮相对 R88 的净正确次数，旧类、新类按物理记录相加。两台接收机、42 种重复轮换，每档 2,520 次旧类、8,400 次新增判别。每种设置含相同物理记录，变化用于机制分析。',
                  '|模板支持|宽度估计|三条旧类差|三条新类差|四条旧类差|四条新类差|',
                  '|---|---|---:|---:|---:|---:|'])
    with (root/'docs/SCALR_NEIGHBOR_WIDTH_REPLAY_20261227.csv').open(encoding='utf8') as f:
        widths=list(csv.DictReader(f))
    for mode,model,scale in [('old','仅旧','仅旧'),('width','仅旧','联合'),('template','联合','该模板的旧类对'),
                             ('transport','联合','旧模板的原始宽度'),('joint','联合','联合，R88')]:
        delta=[]
        for shots in ('3','4'):
            rows=[r for r in widths if r['mode']==mode and r['n']=='26' and r['shots']==shots]
            if len(rows)!=84:
                raise ValueError('Incomplete K3/K4 phase replay')
            for cohort in ('old','new'):
                delta.append(sum(int(x[cohort+'_fixed'])-int(x[cohort+'_broken']) for x in rows))
        parts.append(f'|{model}|{scale}|'+'|'.join(f'{v:+d}' for v in delta)+'|')
    parts.extend(['[完整回放记录](SCALR_NEIGHBOR_WIDTH_REPLAY_20261227.csv)共 2,520 行。全部 504 个 R88 基线前缀的原旧、累计新增和本批正确数都与上一份回放一致。这里的全部原始六类均参与分类和适应，与前面的身份排除局部实验有不同的估计范围。',
                  '只让宽度使用新增支持在局部实验中有正收益，放回完整注册后，相对全联合估计，三条和四条的新增净少对 6 和 30 次。冻结旧模板的原始宽度、更新联合模板，在四条条件下多对 6 次新增但少对 8 次原旧。暂时保留 R88 的联合拟合。以上来自开发支持回放，正式 K5 仍按预登记执行。'])
    return parts


def align_rows(root):
    if __package__:
        from .scalr_exchange_report import analyze
    else:
        from scalr_exchange_report import analyze
    tasks=[('R86','开发','20261227-phase2-scalr-align-mix03-s2026092701-r86'),('R87','复验','20261227-phase2-scalr-align-mix02-s2026092702-r87')]
    parts=['## PAMF 的多分支判别与等距标签对齐',
           '[交互结果及损失分解](SCALR_ALIGN_20261227.html) · [单条预测和距离接口](SCALR_REGISTRATION_20261226.md#r86-多分支判别与等距标签对齐) · [逐身份与接收机剔除](SCALR_ALIGN_OMISSION_20261227.csv)',
           'R86 在 R82 的冻结判别基础上增加等距嵌入校正。R86 和 R87 均通过 P0。R87 的两个支持池、五台接收机共 10 个单元，旧类、新类与 H 均逐单元提高，净多判对 622 次。原旧类、历史新增和本批分别净多对 224、151、247 次。旧类损失由 4.534 降至 4.291 个百分点，达标单元由 6 个增加到 8 个。P02 的 7-14 及 7-7 仍为 5.168 和 6.581 个百分点。开发组的历史新增下降 0.148 个百分点，复验提高 0.147 个百分点。',
           'R86 在 R82 的原判保护和共享相位校正后，保留原七路 PAMF 证据，以四视图标签空间进行有界的组间竞争校正。等距原型、双相位和即时分类组内一致时才补充该组判别。冻结 PAMF 识别器和原分类头，每类五条支持，全部已注册类直接竞争，拒识关闭，未运行 DURA。',
           '|任务|方法|首批原旧保持 %|末轮旧类 %|新类 %|H %|宏 F1 %|旧类损失（百分点）|',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    notes=[]
    distances=[]
    with (root/'docs/SCALR_ALIGN_OMISSION_20261227.csv').open(encoding='utf8') as f:
        omit=list(csv.DictReader(f))
    for tag,title,rid in tasks:
        path=root/'automation_reports/CV-SincNet'/rid
        stages=analyze(path,'align')
        d=stages[20]
        link='../automation_reports/CV-SincNet/'+rid
        v=json.loads((path/'results/verdict.json').read_text(encoding='utf8'))['S0Q0']
        for k,name in [('rephase','R70'),('accord','R80'),('reconcile','R82'),('align_rank','仅重排'),
                       ('align_gate','仅竞争'),('align_guard','原始组单向保护'),('align','R86')]:
            first=stages[5]['stability'][k][0]
            vals='|'.join(f'{d["table"][k][m]:.3f}' for m in ('old','new','H','f1','loss'))
            parts.append(f'|[{tag} {title}]({link}/report.md)|{name}|{first:.3f}|{vals}|')
        a=d['table']['align']
        u=d['units']
        better=[sum(t['align'][k]>t['reconcile'][k] for t in u.values()) for k in ('old','new','H')]
        good=sum(t['align']['loss']<=5 for t in u.values())
        diff='、'.join(f'{v["delta82"][k]:+.3f}' for k in ('old','new','H'))
        drop=[r for r in omit if r['run']==rid and r['method']=='reconcile' and r['n']=='20']
        floor=[min(float(r[k]) for r in drop if r['contrast']==scope)
               for k,scope in [('old','omit_old'),('new','omit_new'),('H','omit_rx')]]
        low='、'.join(f'{b:+.3f}' for b in floor)
        with (path/'results/paired.csv').open(encoding='utf8') as f:
            rows=[r for r in csv.DictReader(f) if r['arm']=='align' and r['ref']=='reconcile' and r['n']=='20']
        wins,losses=[sum(int(r[k]) for r in rows) for k in ('wins','losses')]
        notes.extend([f'{tag} 对 R82 的旧类、新类和 H 差为 {diff} 个百分点，分别有 {better[0]}、{better[1]}、{better[2]} 个单元提升。'
                      f'{good}/{len(u)} 个单元的旧类损失不超过 5 个百分点。按记录计纠正 {wins} 次、误改 {losses} 次，净变化 {wins-losses:+d} 次。'
                      f'逐次移去一个旧身份、一个新身份、一台接收机时，三项对应的最小差为 {low} 个百分点。',
                      f'{tag} 的原旧类起点为 {a["B"]:.3f}%，只在组内判别为 {a["R"]:.3f}%，跨组挤出 {a["displacement"]:.3f} 个百分点。'
                      f'排除被测身份的辅助共享估计增益为 {v["heldout"]:+.3f} 个百分点，完整算法共享相位的排名贡献 {d["attr"]["R86"]["rank"]:+.3f}、组别贡献 {d["attr"]["R86"]["gate"]:+.3f}，'
                      f'净贡献 {d["attr"]["R86"]["net"]:+.3f} 个百分点。两个对照中的分类器、支持排除条件与竞争方式不同。'])
        for group,label in [('all','全部'),('old','原旧'),('new','累计新增')]:
            for key,desc in [('combined','四视图'),('simplex','等距标签')]:
                x=d['geom'][group][key]
                distances.append(f'|{tag} {label}|{desc}|{x["nearest"]:.3f}|{x["relative_gap"]:.5f}|{x["q10"]:.5f}|{x["agreement"]:.3f}|')
    parts.extend(notes)
    parts.extend(['### 等距标签和原距离的比较',
                  '保留四视图白化距离，用等长正交标签目标替代岭嵌入的经验类中心。距离小者优先，相对间隔为最近异类距离减本类距离再除以两者之和。P10 是逐类下十分位再按单元与身份等权平均。已知类分类与开集拒识分开评测，本表只涉及已知类。',
                  '|任务与身份组|距离|最近原型召回 %|平均相对间隔|P10|与分类一致 %|','|---|---|---:|---:|---:|---:|',*distances,
                  'R87 相对 R82 的旧类增益为 0.243 个百分点，按两个替换次序平均，组别选择贡献 0.228，组内排名贡献 0.015。等距原型相对四视图的最近邻召回高 0.911 个百分点，旧类、新类各高 1.284、0.799 个百分点。P10 提高 0.00890，平均相对间隔下降 0.00345。旧类组内识别高于原起点 1.348 个百分点，跨组挤出仍达 5.640 个百分点。在不增加其他错误的理想条件下，需挽回超过 76.09% 的挤出量才能实现负损失。共享信息在完整判别器中的净贡献仍然偏小。',
                  '### 支持集回放和泛用性',
                  'P01 两台接收机的 260 条支持用于开发，各轮换重复这些物理记录。每类留一条测试，三条拟合时再排除一条，轮换新增类顺序。1 至 24 组里，相对 R82，三条拟合时末轮旧类、新类净增 4、11 次，四条拟合时净增 8、16 次。25 至 30 组属于既有轮换。冻结后轮换 31 至 36 的末轮结果中，三条拟合旧类净多对 1 次、新类净少对 2 次，四条拟合旧类与新增净多对 3、4 次。更少支持下收益仍有波动。两个池共享接收机，正式面板曾用于历史评估。本轮按预先固定的算法和判据执行，无查询拟合或按身份调参。',
                  '[回放记录](SCALR_ALIGN_STRESS_20261227.csv) · [标签重排](SCALR_ALIGN_PERMUTATION_20261227.csv)。两台接收机四个前缀同步重排支持、类标签和冻结头列，590 次前缀内判别的首选均保持，最大绝对分差约 2.28×10⁻¹¹。该检查仅验证编号置换性质。'])
    parts.extend(['### 跨接收机和历史批表现',
                  '每行汇总一台接收机，同一接收机跨支持池等权。旧类损失为同一方法六类起点减末轮旧类召回，差值均相对同输入的 R82，单位为百分点。历史批是先前注册的十个新类，本批是末轮注册的十个新类。',
                  '|任务|接收机|池数|旧类损失|旧类差|历史批差|本批差|全部新类差|H 差|',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    for tag,_,rid in tasks:
        with (root/'automation_reports/CV-SincNet'/rid/'results/units.csv').open(encoding='utf8') as f:
            cells={(r['pool'],r['rx'],r['arm']):r for r in csv.DictReader(f)
                   if r['n']=='20' and r['arm'] in ('align','reconcile')}
        for rx in sorted({r for _,r,_ in cells}):
            pools=sorted({p for p,r,_ in cells if r==rx})
            def avg_cell(key,name):
                return sum(float(cells[p,rx,name][key]) for p in pools)/len(pools)
            loss=avg_cell('loss','align')
            differences=[avg_cell(m,'align')-avg_cell(m,'reconcile') for m in ('old','historical','added','new','H')]
            parts.append(f'|{tag}|{rx}|{len(pools)}|{loss:.3f}|'+'|'.join(f'{v:+.3f}' for v in differences)+'|')
    history=analyze(root/'automation_reports/CV-SincNet/20261227-phase2-scalr-reconcile-mix02-s2026092702-r83','reconcile')[20]
    parts.extend(['### 为什么共享信息在辅助判别器上增益大',
                  '下表在 R83 的两池五接收机上复算同一批历史预测。排除被测旧身份参与域估计的辅助实验提高约 4.730 个百分点。表内全部原旧身份均可参与域估计，每一行只在该方法内比较联合估计和旧类估计。各列按全部旧类样本计，逐身份、逐单元等权，单位为百分点。',
                  '|方法|组内纠正|组内误改|纠正后判对|纠正后被挤出|排序贡献|组别贡献|全类净差|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for key,title in [('plain','辅助核岭'),('white','辅助加白化'),('R70','完整 R70'),('R82','完整 R82')]:
        item=history['attr'][key]
        fixed=item['saved_repair']+item['lost_repair']
        values=(fixed,fixed-item['restricted'],item['saved_repair'],item['lost_repair'],
                item['rank'],item['gate'],item['net'])
        parts.append('|'+title+'|'+'|'.join(f'{v:.3f}' for v in values)+'|')
    parts.extend(['R70 的组内纠正为 1.100，反向误改为 0.797，约 0.402 的纠正又输给新增类。辅助加白化能从组别选择获得 2.457，而 R70 只得到 0.002。完整方法里两种相位估计通常沿用相同的竞争结果。R82 进一步减少误改，同时也减少可触发的纠正。边际差变小的两个直接原因是组内正反改判互相抵消，以及跨组选择随共享估计变化很少。',
                  '组内纠正等于纠正后判对与被挤出之和。排序和组别两项以两种替换次序平均，其和等于全类净差。各行是独立配对对照，行与行之间的差值不作串联因果归因。'])
    return parts


def contrast_rows(root):
    if __package__:
        from .scalr_exchange_report import analyze
    else:
        from scalr_exchange_report import analyze
    tasks=[('R84','开发','20261227-phase2-scalr-contrast-mix03-s2026092701-r84')]
    parts=['## 七路 PAMF 投影差值与等距原型',
           '[交互结果及损失分解](SCALR_CONTRAST_20261227.html) · [单条预测和距离接口](SCALR_REGISTRATION_20261226.md#r84-七路投影差值与等距原型) · [逐身份与接收机剔除](SCALR_CONTRAST_OMISSION_20261227.csv)',
           'R84 在 P01 两台接收机上通过 P0。相对 R82，原旧类召回高 0.045 个百分点，累计新增低 0.321，H 低 0.161。新增和 H 都超出 0.10 个百分点的复验容差，按预登记未启动 R85。分类基线继续用 R82。旧类多对 9 次，历史新增少对 109 次，本批少对 22 次。两台接收机的新增召回均下降。',
           'R84 在 R82 的原判保护和共享相位校正后，利用同一条原始信号的两套冻结投影差值，按七路判别和 PA 分支证据调整历史与本批的竞争，并补充未获一致意见的新类排序。冻结 PAMF 识别器和原分类头，每类五条支持，全部已注册类直接竞争，拒识关闭，未运行 DURA。',
           '|任务|方法|首批原旧保持 %|末轮旧类 %|新类 %|H %|宏 F1 %|旧类损失（百分点）|',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    notes=[]
    distances=[]
    with (root/'docs/SCALR_CONTRAST_OMISSION_20261227.csv').open(encoding='utf8') as f:
        omit=list(csv.DictReader(f))
    for tag,title,rid in tasks:
        path=root/'automation_reports/CV-SincNet'/rid
        stages=analyze(path,'contrast')
        d=stages[20]
        link='../automation_reports/CV-SincNet/'+rid
        v=json.loads((path/'results/verdict.json').read_text(encoding='utf8'))['S0Q0']
        for k,name in [('rephase','R70'),('accord','R80'),('reconcile','R82'),('contrast_rank','仅重排'),
                       ('contrast_gate','仅竞争'),('contrast_mean','仅均值竞争'),('contrast','R84')]:
            first=stages[5]['stability'][k][0]
            vals='|'.join(f'{d["table"][k][m]:.3f}' for m in ('old','new','H','f1','loss'))
            parts.append(f'|[{tag} {title}]({link}/report.md)|{name}|{first:.3f}|{vals}|')
        a=d['table']['contrast']
        u=d['units']
        better=[sum(t['contrast'][k]>t['reconcile'][k] for t in u.values()) for k in ('old','new','H')]
        good=sum(t['contrast']['loss']<=5 for t in u.values())
        diff='、'.join(f'{v["delta82"][k]:+.3f}' for k in ('old','new','H'))
        drop=[r for r in omit if r['run']==rid and r['method']=='reconcile' and r['n']=='20']
        floor=[min(float(r[k]) for r in drop if r['contrast']==scope)
               for k,scope in [('old','omit_old'),('new','omit_new'),('H','omit_rx')]]
        low='、'.join(f'{b:+.3f}' for b in floor)
        with (path/'results/paired.csv').open(encoding='utf8') as f:
            rows=[r for r in csv.DictReader(f) if r['arm']=='contrast' and r['ref']=='reconcile' and r['n']=='20']
        wins,losses=[sum(int(r[k]) for r in rows) for k in ('wins','losses')]
        notes.extend([f'{tag} 对 R82 的旧类、新类和 H 差为 {diff} 个百分点，分别有 {better[0]}、{better[1]}、{better[2]} 个单元提升。'
                      f'{good}/{len(u)} 个单元的旧类损失不超过 5 个百分点。按记录计纠正 {wins} 次、误改 {losses} 次，净变化 {wins-losses:+d} 次。'
                      f'逐次移去一个旧身份、一个新身份、一台接收机时，三项对应的最小差为 {low} 个百分点。',
                      f'{tag} 的原旧类起点为 {a["B"]:.3f}%，只在组内判别为 {a["R"]:.3f}%，跨组挤出 {a["displacement"]:.3f} 个百分点。'
                      f'排除被测身份的辅助共享估计增益为 {v["heldout"]:+.3f} 个百分点，完整算法共享相位的排名贡献 {d["attr"]["R84"]["rank"]:+.3f}、组别贡献 {d["attr"]["R84"]["gate"]:+.3f}，'
                      f'净贡献 {d["attr"]["R84"]["net"]:+.3f} 个百分点。两个对照中的分类器、支持排除条件与竞争方式不同。'])
        for group,label in [('all','全部'),('old','原旧'),('new','累计新增')]:
            for key,desc in [('combined','四视图'),('simplex','等距标签')]:
                x=d['geom'][group][key]
                distances.append(f'|{tag} {label}|{desc}|{x["nearest"]:.3f}|{x["relative_gap"]:.5f}|{x["q10"]:.5f}|{x["agreement"]:.3f}|')
    parts.extend(notes)
    parts.extend(['### 等距标签和原距离的比较',
                  '保留四视图白化距离，用等长正交标签目标替代岭嵌入的经验类中心。距离小者优先，相对间隔为最近异类距离减本类距离再除以两者之和。P10 是逐类下十分位再按单元与身份等权平均。已知类分类与开集拒识分开评测，本表只涉及已知类。',
                  '|任务与身份组|距离|最近原型召回 %|平均相对间隔|P10|与分类一致 %|','|---|---|---:|---:|---:|---:|',*distances,
                  '末轮等距读出的最近邻召回提高 0.754 个百分点，原旧和累计新增分别提高 2.076 和 0.357 个百分点。相对间隔 P10 提高 0.00733，平均相对间隔下降 0.00544。等距读出独立提供给拒识模块，本轮无未知类验证。',
                  '### 支持集回放和泛用性',
                  'P01 两台接收机的 260 条支持用于开发，各轮换重复这些物理记录。每类留一条测试，三条拟合时再排除一条，轮换新增类顺序。1 至 24 组里，相对 R82，三条拟合时末轮旧类、新类净增 3、4 次，四条拟合时净增 3、14 次。冻结后 25 至 30 组分别净增 3、5 次和 2、1 次。后者去掉贡献最大的新身份后，新类净少 3 次。两个池共享接收机，正式面板曾用于历史评估。本轮按预先固定的算法和判据执行，无查询拟合或按身份调参。',
                  '[回放记录](SCALR_CONTRAST_STRESS_20261227.csv) · [支持距离试验](SCALR_CONTRAST_DISTANCE_20261227.csv) · [标签重排](SCALR_CONTRAST_PERMUTATION_20261227.csv)。两台接收机四个前缀同步重排支持、类标签和冻结头列，590 次前缀内判别的首选均保持，最大绝对分差约 2.28×10⁻¹¹。该检查仅验证编号置换性质。'])
    return parts


def reconcile_rows(root):
    try:
        from .scalr_exchange_report import analyze
    except ImportError:
        from scalr_exchange_report import analyze
    tasks=[('R82','开发','20261227-phase2-scalr-reconcile-mix03-s2026092701-r82'),('R83','复验','20261227-phase2-scalr-reconcile-mix02-s2026092702-r83')]
    parts=['## 原始判断保护与跨组相位校正',
           '[交互分析与保持率分解](SCALR_RECONCILE_20261227.html) · [注册接口](SCALR_REGISTRATION_20261226.md#r82-原始判断保护与跨组相位校正) · [三条与四条压力回放](SCALR_RECONCILE_STRESS_20261227.csv) · [身份和接收机剔除](SCALR_RECONCILE_OMISSION_20261227.csv) · [编号置换](SCALR_RECONCILE_PERMUTATION_20261227.csv)',
           'R82 以 R80 为匹配对照。冻结 PAMF 头在原始六类内更支持起点、当前分类又不支持改判时，恢复起点次序。对被双重证据确认的纠错使用纠正后分差，对恢复原判的记录保留联合相位的有符号竞争信息。正式 K5，受扰原始 IQ，拒识关闭，未使用 DURA。',
           '|面板|方案|首批旧类保持 %|末轮旧类 %|新增 %|H %|宏 F1 %|旧类损失（百分点）|',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    summary=[]
    shifts=[]
    with (root/'docs/SCALR_RECONCILE_OMISSION_20261227.csv').open(encoding='utf8') as f:
        omit=list(csv.DictReader(f))
    for tag,title,rid in tasks:
        path=root/'automation_reports/CV-SincNet'/rid
        stages=analyze(path,'reconcile')
        d=stages[20]
        link='../automation_reports/CV-SincNet/'+rid
        for k,name in [('rephase','R70'),('concord','R74'),('accord','R80'),('reconcile_rank','只保护原判'),
                       ('reconcile_credit','再奖励纠错'),('reconcile','R82 完整')]:
            h=stages[5]['stability'].get(k)
            if h is None:
                with (path/'results/summary.csv').open(encoding='utf8') as f:
                    first=float(next(r['old_retention'] for r in csv.DictReader(f) if r['arm']==k and r['n']=='5'))
            else:
                first=h[0]
            vals='|'.join(f'{d["table"][k][m]:.3f}' for m in ('old','new','H','f1','loss'))
            parts.append(f'|[{tag} {title}]({link}/report.md)|{name}|{first:.3f}|{vals}|')
        v=json.loads((path/'results/verdict.json').read_text(encoding='utf8'))['S0Q0']
        u=d['units']
        both=sum(t['reconcile']['old']>t['accord']['old'] and t['reconcile']['new']>t['accord']['new'] for t in u.values())
        delta=v['delta80']
        summary.append(f'{tag} 相对 R80，旧类、新类、H 分别变化 {delta["old"]:+.3f}、{delta["new"]:+.3f}、{delta["H"]:+.3f} 个百分点。'
                       f'{both}/{len(u)} 个配对单元同时提高新旧类。首批旧类保持率变化 {v["first_gain80"]:+.3f} 个百分点。'
                       f'最低相邻原旧、历史新增保持率为 {min(v["old"]):.3f}% 和 {min(v["historical"]):.3f}%。P0 {"通过" if v["P0"] else "未通过"}。')
        a=d['attr']
        summary.append(f'{tag} 的共享相位映射相对仅旧估计贡献 {a["R82"]["net"]:+.3f} 个百分点；'
                       f'在 R80 上依次加入原判保护、纠错奖励、联合相位分差，旧类召回依次改变 {a["protect"]["net"]:+.3f}、'
                       f'{a["credit"]["net"]:+.3f} 和 {a["reuse"]["net"]:+.3f} 个百分点。'
                       f'原始六类的内部损失 {d["table"]["reconcile"]["internal"]:+.3f}，跨组挤出 {d["table"]["reconcile"]["displacement"]:.3f} 个百分点。')
        def low(kind,key):
            return min(float(r[key]) for r in omit if r['run']==rid and r['method']=='accord' and r['n']=='20' and r['contrast']==kind)
        summary.append(f'{tag} 逐一移去一个旧类、一个新类、一个接收机的评分权重，相对 R80 的旧类召回、新类召回、H 最小差分别为 '
                       f'{low("omit_old","old"):+.3f}、{low("omit_new","new"):+.3f} 和 {low("omit_rx","H"):+.3f} 个百分点。移去接收机时合并去掉对应所有支持池。')
        for name,key in [('R80','accord'),('R82','reconcile')]:
            s=stages[5]['stability'][key]
            shifts.append('|'+tag+'|'+name+'|'+'|'.join(map(str,s[1:]))+'|')
    parts.extend([*summary,'R82 的两单元开发组与 R83 的两池五接收机复验都通过 P0。开发组首批多保住 284 次原正确也少纠回 248 次，末轮旧类和 H 比 R80 分别低 0.086、0.014 个百分点。R83 的首批原正确中有 86007 次保持，较 R80 多 1471 次。原始类别之间的误改减少 1467 次，转到新类减少 4 次，少纠回 562 次错误。R83 旧类损失均值 4.534 个百分点，6/10 个单元不超过 5，最差为 6.981。保留 R82 为当前跨接收机主候选，R80 继续作为稳定配对对照。','### 首批此前正确记录的变化',
                  '这里合计物理判别次数。保持率按每个单元分别计算后等权汇总。此前正确等于仍然正确、转到本批和其他误改之和。另列纠回次数。',
                  '|面板|方法|此前正确|仍然正确|转到本批|其他误改|另行纠回|',
                  '|---|---|---:|---:|---:|---:|---:|',*shifts,
                  '### 相同物理记录的压力对照',
                  '在 P01 每类五条支持中轮流留一，四条拟合时使用其余全部记录，三条拟合时再排除相邻的一条。两种拟合的留出记录相同，不改变正式预算。轮换 1 至 18 用于开发，19 至 24 固定代码后评分。每台接收机各自拟合，次数跨轮换重复。',
                  '|轮换|每类拟合数|方案|首批失去 / 原正确|首批内部误改|末轮旧类正确|末轮新类正确|',
                  '|---|---:|---|---:|---:|---:|---:|'])
    with (root/'docs/SCALR_RECONCILE_STRESS_20261227.csv').open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    for subset,title in [('study','开发'),('reserved','保留')]:
        for shots in ('3','4'):
            for key,tag in [('accord','R80'),('reconcile','R82')]:
                group=[r for r in rows if r['split']==subset and r['shots']==shots and r['arm']==key]
                def total(n,k):
                    return sum(int(r[k]) for r in group if int(r['n'])==n)
                parts.append(f'|{title}|{shots}|{tag}|{total(5,"old_lost")} / {total(5,"old_prior")}|{total(5,"internal_broken")}|'
                             f'{total(20,"old_correct")} / {total(20,"old_n")}|{total(20,"new_correct")} / {total(20,"new_n")}|')
    parts.append('保留轮换中，三条拟合时末轮旧类多对 3 次、新类少对 2 次；四条拟合时旧类多对 1 次、新类持平。这些支持回放只诊断同一已知样本池上的敏感性。')
    parts.extend(['### 末轮配对与稳定性',
                  '保持和纠错互有取舍。下面在同一批末轮观测上比较 R82 与 R80，以组内原始物理判别次数相加。宏召回先对各身份等权，再对各单元等权。各池的同源记录存在重复。',
                  '|面板|真实身份组|观测次数|从错转对|从对转错|净增|',
                  '|---|---|---:|---:|---:|---:|'])
    follow=[]
    for tag,title,rid in tasks:
        folder=root/'automation_reports/CV-SincNet'/rid/'results'
        with (folder/'paired.csv').open(encoding='utf8') as f:
            pairs=[r for r in csv.DictReader(f) if r['arm']=='reconcile' and r['ref']=='accord' and r['n']=='20']
        for val,t in [('old','原始'),('historical','历史新增'),('added','本批新增'),(None,'合计')]:
            sel=[r for r in pairs if val is None or r['group']==val]
            count,wins,losses,net=[sum(int(r[k]) for r in sel) for k in ('count','wins','losses','net')]
            if not sel or wins-losses!=net:
                raise ValueError('Broken paired total')
            parts.append(f'|{tag}|{t}|{count}|{wins}|{losses}|{net:+d}|')
        with (folder/'units.csv').open(encoding='utf8') as f:
            rows=[r for r in csv.DictReader(f) if r['arm'] in ('accord','reconcile') and r['n']=='20']
        a=[r for r in rows if r['arm']=='reconcile']
        b=[r for r in rows if r['arm']=='accord']
        if [(r['pool'],r['rx']) for r in a]!=[(r['pool'],r['rx']) for r in b]:
            raise ValueError('Mismatched enrollment units')
        better=[sum(float(x[k])>float(y[k]) for x,y in zip(a,b)) for k in ('old','new','H')]
        good=sum(float(r['loss'])<=5 for r in a)
        follow.append(f'{tag} 的 {len(a)} 个单元中，旧类、新类、H 各有 {better[0]}、{better[1]}、{better[2]} 个单元超过 R80。'
                      f'旧类损失不超过 5 个百分点的单元有 {good} 个。')
    parts.extend(follow)
    parts.extend(['### 复验中的收益来源与未解问题',
                  'R83 末轮相对 R80 的旧类召回提升 0.625 个百分点，其中组内排序贡献 0.623，组别选择贡献 0.002。相对 R70 的旧类、新类及 H 分别提高 0.774、0.612、0.684 个百分点，净多判对 1942 次。逐一移去一台接收机后，R82 相对 R80 的旧类最小增益 0.415 个百分点，H 最小增益 0.186 个百分点。累计新增整体仅高 0.004 个百分点，移去一个新增身份后的最小差约 −0.002 个百分点，应按基本持平理解。',
                  '相位共享对旧类的贡献取决于对照范围。原始六类中被评价的身份不参与估计时，辅助分类器增益为 4.730 个百分点；全部原始身份都可用于估计时，白化辅助混合增益为 3.851，其中组别贡献 2.457。完整 R82 中，联合相位相对仅旧估计的旧类差为 0.075，其中排序和组别贡献分别为 0.047 和 0.028。R80 的对应净差为 0.159。旧类保护是本轮主要收益，共享信息在完整算法中的边际收益仍有限。',
                  '末轮旧类在原组内达到 87.497%，高于初始 86.161%。全部在册身份竞争后为 81.627%，出现 5.870 个百分点的挤出。保持内部次序并假定其他判别无新增错误时，要转为负损失需净挽回约 77.24% 以上的挤出。新旧单元合计并非独立接收机数量。受扰原始 IQ、冻结 PAMF、已知类闭集。几何对照只评价已知类，未知拒识需独立验证。'])
    parts.extend(['### 小样本原型距离的敏感性',
                  '[逐组距离记录](SCALR_RECONCILE_DISTANCE_20261227.csv)使用 P01 同一批合法支持，在 24 个轮换、两台接收机上比较末轮最近原型。下表每种样本量含 6240 次重复判别，其中旧类 1440 次、新类 4800 次。每折重建四视图核、白化和岭嵌入。间隔为（最近异类距离 − 本类距离）除以两者之和。P10 在各接收机的单次轮换内计算再等权平均，与正式逐身份 P10 分列。',
                  '|拟合条数|距离|旧类正确|新增正确|全部正确|相对间隔|间隔 P10|',
                  '|---:|---|---:|---:|---:|---:|---:|'])
    with (root/'docs/SCALR_RECONCILE_DISTANCE_20261227.csv').open(encoding='utf8') as f:
        geo=list(csv.DictReader(f))
    labels={'r74':'四视图联合','variance_adjusted':'减去中心方差','predictive':'加上中心方差',
            'cos':'角距离','center_cos':'居中后的角距离','center_unit':'居中后逐样本单位化','class_cov':'类别协方差收缩'}
    for shots in ('3','4'):
        for k,label in labels.items():
            cells=[r for r in geo if r['method']==k and r['fit_count']==shots]
            counts=[sum(int(r['correct']) for r in cells if r['group']==tag) for tag in ('old','new','all')]
            full=[r for r in cells if r['group']=='all']
            if counts[0]+counts[1]!=counts[2] or len(full)!=48:
                raise ValueError('Inconsistent geometry breakdown')
            a,b=[sum(float(r[key]) for r in full)/len(full) for key in ('mean_gap','p10')]
            parts.append(f'|{shots}|{label}|{counts[0]}|{counts[1]}|{counts[2]}|{a:.5f}|{b:.5f}|')
    parts.append('居中后逐样本单位化，三条拟合净增 42 次，两台接收机各 21 次。四条拟合旧类多对 22 次、新类少对 38 次。类别协方差收缩在两种预算下的总变化为 −4 和 +5 次。轮换 19 至 24 用于先前 R82 的保留检查，这里的距离比较是开发分析。正式运行和拒识接口均保持原四视图几何。')
    return parts


def accord_rows(root):
    try:
        from .scalr_exchange_report import analyze
    except ImportError:
        from scalr_exchange_report import analyze
    tasks=[('R80','开发','20261227-phase2-scalr-accord-mix03-s2026092701-r80'),('R81','复验','20261227-phase2-scalr-accord-mix02-s2026092702-r81')]
    parts=['## 旧类候选确认与 PAMF 互补重排',
           '[交互分析](SCALR_ACCORD_20261227.html) · [注册接口](SCALR_REGISTRATION_20261226.md#r80-旧类候选确认与互补重排) · [轮换](SCALR_ACCORD_ROTATION_20261227.csv) · [剔除敏感性](SCALR_ACCORD_OMISSION_20261227.csv) · [编号置换](SCALR_ACCORD_PERMUTATION_20261227.csv)',
           'R80 从 R78 继续。双相位叠加得到的旧类首选需得到至少一种单路判断或四视图原型的支持。对历史新增和本批，PAMF 先同相位核对；分歧时再同当前分类器核对。每组只采用其中一种修正。四视图原型和独立 PAMF 读出保持。K5，受扰原观测，冻结三视图 PAMF，关闭 DURA 和拒识。',
           '|面板|方法|原始旧类 %|累计新增 %|H %|宏 F1 %|旧类损失|首批保持率 %|',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    comments=[]
    with (root/'docs/SCALR_ACCORD_OMISSION_20261227.csv').open(encoding='utf8') as f:
        checks=list(csv.DictReader(f))
    for tag,title,rid in tasks:
        path=root/'automation_reports/CV-SincNet'/rid
        stages=analyze(path,'accord')
        d=stages[20]
        link='../automation_reports/CV-SincNet/'+rid
        choices=[('rephase','R70'),('concord','R74')]
        if tag=='R80':
            choices.append(('renew','R78'))
        choices.append(('accord','R80'))
        for k,label in choices:
            origin=path if k!='renew' else path.parent/'20261227-phase2-scalr-renew-mix03-s2026092701-r78'
            with (origin/'results/summary.csv').open(encoding='utf8') as f:
                rows={int(r['n']):r for r in csv.DictReader(f) if r['arm']==k}
            vals='|'.join(f'{float(rows[20][m]):.3f}' for m in ('old','new','H','f1','loss'))
            parts.append(f'|[{tag} {title}]({link}/report.md)|{label}|{vals}|{float(rows[5]["old_retention"]):.3f}|')
        v=json.loads((path/'results/verdict.json').read_text(encoding='utf8'))['S0Q0']
        delta=v['delta74']
        comments.append(f'{tag} 相对 R74 的旧类、新类和 H 分别变化 {delta["old"]:+.3f}、{delta["new"]:+.3f} 和 {delta["H"]:+.3f} 个百分点。'
                        f'原始、历史新增最低相邻保持率为 {min(v["old"]):.3f}%、{min(v["historical"]):.3f}%。P0 {"通过" if v["P0"] else "未通过"}。')
        g=d['attr']
        comments.append(f'{tag} 共享相位对旧类的净贡献为 {g["R80"]["net"]:+.3f} 个百分点。原始六类内部损失 {d["table"]["accord"]["internal"]:+.3f}，跨组挤出 {d["table"]["accord"]["displacement"]:.3f} 个百分点。'
                        f'四视图与独立 PAMF 原型识别率为 {d["geom"]["all"]["combined"]["nearest"]:.3f}%、{d["geom"]["all"]["native"]["nearest"]:.3f}%。')
        for method,other in choices[:-1]:
            def vals_for(kind,field):
                return [float(r[field]) for r in checks if r['run']==rid and r['method']==method and r['n']=='20' and r['contrast']==kind]
            x,y,z=vals_for('omit_old','old'),vals_for('omit_new','new'),vals_for('omit_rx','H')
            comments.append(f'{tag} 相对 {other}，逐一移去旧类身份后旧类召回最小差 {min(x):+.3f}，逐一移去新类身份后新类召回最小差 {min(y):+.3f}，整台接收机移去后的 H 最小差 {min(z):+.3f} 个百分点。')
    parts.extend(['损失用百分点表示，保持率以先前判对的物理记录为分母。R78 只有开发组，R79 未启动。移去身份或接收机只改变评分汇总，所有竞争类别和预测都固定。',*comments,'R80 开发面板相对 R78 旧类、新类和 H 分别提高 0.379、0.054、0.195 个百分点，首批旧类保持率由 94.900% 提高到 96.118%。R81 相对 R70 在 10/10 个单元提高新类召回，8/10 个单元的新旧类同时提高，末轮 262664 次查询净多判对 1241 次。新类和 H 在移去任意接收机后仍提高，旧类在去掉一台接收机后最小差为 −0.068 个百分点。旧类损失 5.159 个百分点，仅 5/10 个单元在 5 以内。首批保持率 94.381%，未通过 95% 下限，R70 继续作为稳定参照。',
                  '### 支持轮换的首批保持与末轮表现',
                  '每个组合固定原六类教师列，改变新类到达次序和物理留一折，每类四条拟合。下表跨接收机、轮换汇总正确次数，重复记录只用于排序敏感性分析，和完整 K5 正式评分分列。',
                  '|轮换|方法|首批仍对 / 注册前正确|末轮旧类 / 360|末轮新增 / 1200|',
                  '|---|---|---:|---:|---:|'])
    with (root/'docs/SCALR_ACCORD_ROTATION_20261227.csv').open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    for subset,label in [('dev','1 至 6 开发'),('reserved','7 至 12 已曝光'),('fresh','13 至 18 新增')]:
        for name,tag in [('renew','R78'),('accord','R80')]:
            group=[r for r in rows if r['arm']==name and r['subset']==subset]
            initial=[r for r in group if r['classes']=='11' and r['group']=='old']
            a,b=[sum(int(r[k]) for r in initial) for k in ('kept','previous_correct')]
            x,y=[sum(int(r['correct']) for r in group if r['classes']=='26' and (r['group']=='old')==old) for old in (True,False)]
            parts.append(f'|{label}|{tag}|{a} / {b}|{x}|{y}|')
    parts.append('新增轮换的首批旧类保持从 297/308 提高到 301/308，末轮旧类少对两次、新类少对一次。原顺序与其余轮换的逐身份纠错见记录。')
    parts.extend(['### 首批保持与末轮共享信息',
                  'R81 首批比较只统计在起点判对的同一批原始记录。以下合计跨池、接收机的物理判别次数，用于解释变化；P0 按每个单元计算保持率后再等权汇总。',
                  '|首批方法|上轮正确|本轮保持|转到本批|其他旧类误认|先前错、本轮正确|',
                  '|---|---:|---:|---:|---:|---:|'])
    directory=root/'automation_reports/CV-SincNet'/tasks[-1][2]/'results'
    with (directory/'retention.csv').open(encoding='utf8') as f:
        retained=[r for r in csv.DictReader(f) if r['group']=='old' and r['n']=='5']
    for key,name in [('rephase','R70'),('concord','R74'),('accord_new','R80 关闭原始确认'),('accord','R80')]:
        fields=('previous_correct','kept','to_batch','other_loss','recovered')
        values=[sum(int(r[field]) for r in retained if r['arm']==key) for field in fields]
        if values[0]!=sum(values[1:4]):
            raise ValueError('Inconsistent first admission counts')
        parts.append('|'+name+'|'+'|'.join(map(str,values))+'|')
    parts.extend(['R81 首批相对 R70 减少 144 次转到新类，但旧类之间多错 705 次。旧类候选确认比关闭这一步少 726 次组内错认，仍有改进空间。末轮仅旧类竞争可达 86.797%，高于起点 0.637 个百分点；跨组挤出 5.796 个百分点。假定内部排序不变且无新增错误，需净挽回超过约 89.02% 的挤出损失，才会出现负损失。',
                  '末轮辅助核在被测旧身份不参与域估计时提高 4.730 个百分点。完整 R80 中相位共享相对旧估计的增益为 0.159 个百分点，排序贡献 0.127，分组贡献 0.032。此处两条对照的起点与估计范围不同。R80 相对 R74 的净优势 0.178 个百分点由组间竞争贡献 +0.397 和排序贡献 −0.220 组成。额外启用 PAMF 与当前分类器的互补重排将累计新增提高 0.012 个百分点。',
                  '每个面板独立固定预测后才接入真值。两池五接收机包含重复采集，独立硬件仍为五台。拒识联测仍需单独的未知类评测。'])
    parts.extend(['### 七路实际权重与已知类错误',
                  '[逐前缀权重](SCALR_ACCORD_BRANCH_WEIGHTS_20261227.csv)直接读取 N607 支持状态中的 native_weights。每个接收机独立估计，以下为各面板末轮单元均值。七路权重描述辅助空间的系数，各分支对正确率的影响需查消融。',
                  '|面板|签名 1|签名 2|签名 3|身份融合|时间|频率|功放局部|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|'])
    with (root/'docs/SCALR_ACCORD_BRANCH_WEIGHTS_20261227.csv').open(encoding='utf8') as f:
        weights=list(csv.DictReader(f))
    for tag,title,rid in tasks:
        rows=[r for r in weights if r['run']==rid and r['n']=='20']
        names=('sig_1','sig_2','sig_3','identity','time','frequency','pa')
        vals=[sum(float(r[k]) for r in rows)/len(rows) for k in names]
        if abs(sum(vals)-1)>1e-7:
            raise ValueError('Branch weight sum')
        parts.append('|'+tag+'|'+'|'.join(f'{v*100:.2f}%' for v in vals)+'|')
    parts.append('[轮换 13 至 18 的已知类诊断](SCALR_ACCORD_AGREEMENT_20261227.csv)使用 P01 每类四条拟合。在 1560 次末轮判别中，两个原型都同意首选的 822 次中正确 763 次。均不同意的 283 次中仍正确 87 次，其中旧类为 33/51，新类为 54/232。以正确为正类，12 个接收机次序组合的平均 AUROC 为分类首二分差 0.8491、四视图间隔 0.8433、七路间隔 0.8031、最终分类首二分差除以所有列标准差再加两个相对间隔 0.8499。所有诊断均未使用未知类，没有据此调整拒识阈值。')
    return parts


def renew_rows(root):
    try:
        from .scalr_exchange_report import analyze
    except ImportError:
        from scalr_exchange_report import analyze
    tasks=[('R78','开发','20261227-phase2-scalr-renew-mix03-s2026092701-r78')]
    parts=['## 双相位与 PAMF 分支重排',
           '[分组对照和类间距离](SCALR_RENEW_20261227.html) · [注册与距离接口](SCALR_REGISTRATION_20261226.md#r78-双相位与分支重排) · [物理折轮换](SCALR_RENEW_ROTATION_20261227.csv) · [编号置换](SCALR_RENEW_PERMUTATION_20261227.csv)',
           'R78 保留 R74 四视图原型。原始组从 B 加联合相位和仅旧类相位重建次序。历史新增和本批分别重排，PAMF 独立七路距离与相位平均的组内首选一致时才加入七路分数。四视图首选与相位首选相同时，按胜出组的置信度有界调整组分差。原观测、冻结 PAMF、每类五条支持，未启用恢复或拒识。',
           '|面板|分类方法|旧类 %|累计新增 %|H %|宏 F1 %|内部损失|跨组挤出|总损失|',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    comments=[]
    for tag,title,rid in tasks:
        path=root/'automation_reports/CV-SincNet'/rid
        d=analyze(path,'renew')[20]
        units=d['units']
        link='../automation_reports/CV-SincNet/'+rid
        for k,label in [('rephase','R70'),('concord','R74'),('renew_old','加旧类相位'),('renew_rank','再加七路重排'),('renew','R78 完整')]:
            t=d['table'][k]
            if abs(t['loss']-t['internal']-t['displacement'])>1e-6:
                raise ValueError('Incorrect decomposition')
            vals='|'.join(f'{t[m]:.3f}' for m in ('old','new','H','f1','internal','displacement','loss'))
            parts.append(f'|[{tag} {title}]({link}/report.md)|{label}|{vals}|')
        v=json.loads((path/'results/verdict.json').read_text(encoding='utf8'))['S0Q0']
        delta=v['delta74']
        hits=[sum(r['renew'][k]>r['concord'][k] for r in units.values()) for k in ('old','new','H')]
        g=d['attr']
        comments.append(f'{tag} 相对 R74，旧类召回 {delta["old"]:+.3f}、新增召回 {delta["new"]:+.3f}、H {delta["H"]:+.3f} 个百分点。'
                        f'{len(units)} 个单元分别有 {hits[0]}、{hits[1]}、{hits[2]} 个提高。'
                        f'原始六类与历史新增最低相邻保持率为 {min(v["old"]):.3f}% 和 {min(v["historical"]):.3f}%。P0 {"通过" if v["P0"] else "未通过"}。')
        comments.append(f'{tag} 联合相位相对仅旧相位的旧类净增益 {g["R78"]["net"]:+.3f} 个百分点，其中排序贡献 {g["R78"]["rank"]:+.3f}，组别贡献 {g["R78"]["gate"]:+.3f}。'
                        f'按步骤加入双相位、PAMF、新旧组胜出置信后，旧类变化分别为 {g["prior"]["net"]:+.3f}、{g["pamf"]["net"]:+.3f}、{g["strength"]["net"]:+.3f}。'
                        f'同一身份分类标签预算下，辅助核的跨身份留出增益为 {v["heldout"]:+.3f} 个百分点。')
    parts.extend(['三列损失均用百分点。内部损失 B−R 与跨组挤出 R−C 之和是全类竞争总损失 B−C。',*comments,'R78 开发组相对 R74 净多识别 224 条，其中原始六类 41 条、历史新增 93 条、本批新增 90 条。改善集中在组间调整，原六类内部排序与分组贡献分别为 −0.122 和 +0.445 个百分点。只调整组间竞争的消融 H 为 78.866%，按原计划保留为对照。两台接收机的旧类、新类与 H 均提高。相对 R70 移去任一身份后 H 均提高，但旧类最小差为 −0.510 个百分点。首批原旧正确保持率为 94.899834%，未过 95% 门槛，未启动 R79。',
                  '### 物理支持轮换',
                  '只在 P01 当前接收机的 K5 物理支持上，每类留一、四条拟合。固定六个教师类别。随机改变新类到达顺序和各身份留出的物理记录组合，重建所有前缀。各轮换重复使用相同支持，不增加独立样本数。开发轮换 1 至 6 用于筛查。代码冻结后一次统计轮换 7 至 12。原顺序此前已经使用，单独列示。',
                  '|集合|真实组|R74 正确数|R78 正确数|总次数|纠正|误改|去掉贡献最大身份后的净增|',
                  '|---|---|---:|---:|---:|---:|---:|---:|'])
    with (root/'docs/SCALR_RENEW_ROTATION_20261227.csv').open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    for subset,lab in [('natural','原顺序'),('dev','开发轮换'),('reserved','保留轮换')]:
        for original,cohort in [(True,'原始'),(False,'累计新增')]:
            def match(method):
                return [r for r in rows if r['classes']=='26' and r['subset']==subset and r['arm']==method and (r['group']=='old')==original]
            rows0,rows1=match('concord'),match('renew')
            a=sum(int(r['correct']) for r in rows0)
            b,n,fixed,broken=[sum(int(r[k]) for r in rows1) for k in ('correct','count','fixed','broken')]
            delta=[sum(int(r['delta_'+str(k)]) for r in rows1) for k in (range(6) if original else range(6,26))]
            if b-a!=sum(delta) or fixed-broken!=b-a:
                raise ValueError('Unbalanced paired support changes')
            parts.append(f'|{lab}|{cohort}|{a}|{b}|{n}|{fixed}|{broken}|{sum(delta)-max(delta):+d}|')
    parts.append('保留轮换旧类增益涉及 4 个身份，两台接收机分别多对 9、3 次。累计新增分别少对 5 次、多对 4 次。原顺序累计新增少对 4 条。物理折改变后，顺序和拟合样本同时变化，结果用于检查敏感性。')
    parts.extend(['### 拒识接口的已知类诊断',
                  '[保留轮换的各组明细](SCALR_RENEW_AGREEMENT_20261227.csv)。同一记录会在不同物理折组合中出现，以下统计为重复判别次数。以分类首选为参照，若其距离严格小于其他所有类别，记为该空间同意。未拟合阈值。',
                  '|条件|正确 / 总数|正确率|旧类正确 / 总数|新增正确 / 总数|',
                  '|---|---:|---:|---:|---:|',
                  '|全部|1157 / 1560|74.17%|314 / 360|843 / 1200|',
                  '|四视图和七路都同意|758 / 825|91.88%|162 / 170|596 / 655|',
                  '|四视图和七路均不同意|90 / 263|34.22%|33 / 50|57 / 213|',
                  '两路都同意覆盖 52.88%。两路均不同意时，旧类仍有 66% 判断正确。用分类首二分差、四视图相对距离差、独立七路相对距离差、两距离差均值区分已知类正确与错误，12 个接收机次序组合的平均 AUROC 依次为 0.8613、0.8280、0.7899、0.8280。相对距离差为（最近其他类别距离 − 判定类别距离）除以两距离之和。原型分歧可供诊断，未测试未知类。'])
    return parts


def prism_rows(root):
    try:
        from .scalr_exchange_report import analyze
    except ImportError:
        from scalr_exchange_report import analyze
    tasks=[('R76','开发','20261227-phase2-scalr-prism-mix03-s2026092701-r76')]
    parts=['## 七路 PAMF 与分类竞争',
           '[分支与误判交互页](SCALR_PRISM_20261227.html) · [注册接口](SCALR_REGISTRATION_20261226.md#r76-七路-pamf-与双空间判断) · [支持留一](SCALR_PRISM_REPLAY_20261227.csv) · [编号置换](SCALR_PRISM_PERMUTATION_20261227.csv)',
           'R76 在 R74 基础上拆开三个 SIG-TIME 描述，再加入身份融合、时间、频谱和功放局部表示。七个归一化内积核等权，保留相位、子带和波形。R74 的白化与联合首选相同并与辅助首选有分歧时，要求两套距离对同一对候选给出的分差同号，再按均值调整历史组。原六类内部沿用 R70 排序。K5，原观测，拒识关闭。',
           '|面板|分类方法|旧类 %|累计新增 %|H %|宏 F1 %|旧类损失（百分点）|',
           '|---|---|---:|---:|---:|---:|---:|']
    geo=[]
    comments=[]
    for tag,title,rid in tasks:
        path=root/'automation_reports/CV-SincNet'/rid
        d=analyze(path,'prism')[20]
        u=d['units']
        link='../automation_reports/CV-SincNet/'+rid
        for k,label in [('rephase','R70'),('concord','R74'),('prism_raw','去除几何中的 PAMF'),('prism_native','直接七路'),('prism','R76 七路同向')]:
            vals='|'.join(f'{d["table"][k][m]:.3f}' for m in ('old','new','H','f1','loss'))
            parts.append(f'|[{tag} {title}]({link}/report.md)|{label}|{vals}|')
        for k,label in [('without_pamf','去除几何中的 PAMF'),('R74','R74'),('combined','R76')]:
            g=d['geom']['all'][k]
            geo.append(f'|[{tag}]({link}/results/geometry.csv)|{label}|{g["relative_gap"]:.4f}|'
                       f'{g["q10"]:.4f}|{g["nearest"]:.3f}|{g["agreement"]:.3f}|')
        hits=[sum(r['prism'][k]>r['concord'][k] for r in u.values()) for k in ('old','new','H')]
        g=d['attr']
        v=json.loads((path/'results/verdict.json').read_text(encoding='utf8'))['S0Q0']
        comments.append(f'{tag} 的 {len(u)} 个单元中，R76 相对 R74 分别有 {hits[0]}、{hits[1]}、{hits[2]} 个单元的旧类、新类、H 提高。'
                        f'七路几何相对 R74 和去除 PAMF 项的最近原型识别率变化 {v["nearest_delta74"]:+.3f}、{v["nearest_vs_signal"]:+.3f} 个百分点。'
                        f'最低相邻旧类保持率 {min(v["old"]):.3f}%。P0 {"通过" if v["P0"] else "未通过"}。'
                        f'共享相位估计的排序、组别贡献分别为 {g["R76"]["rank"]:+.3f}、{g["R76"]["gate"]:+.3f} 个百分点。')
    parts.extend(['','|面板|原型|平均相对间隔|间隔 P10|最近原型识别率 %|与 R76 首选一致率 %|',
                  '|---|---|---:|---:|---:|---:|',*geo,*comments,
                  'R76 相对 R74 的末轮旧类、新类、H 变化为 +0.005、−0.018、−0.008 个百分点。52,697 条配对查询中，52 条首选变化，纠正 11 条、误改 12 条，另有 29 条错到不同身份。原始组净增 1 条、历史新增净减 2 条、本批不变。两版原六类内部排序相同。原型识别率未超过 R74，按预登记未启动 R77，R70 作为稳定性基线，R74 作为多视图几何对照。',
                  '三种注册顺序的开发回放中，R74 与 R76 末轮均正确识别 159/180 条旧类、427/600 条新增，直接替换为七路后为 159/180、425/600。回放重复使用 P01 的物理支持，每折每类四条拟合。仅在距离项中移除 PAMF 时，冻结分类骨干和已有分类输入仍在。已知类竞争结果不涉及未知拒识。'])
    parts.extend(['### 三视图拆分和 FFT 摘要分别贡献多少',
                  '[支持消融的全部记录](SCALR_PAMF_FACTORIAL_20261227.csv)。末轮 260 条按各自物理身份留一，两个接收机分列。11 类的 24 个短任务合计 1320 次，复用支持，仅作机制诊断。P10 先在每个任务内部计算，再对任务取平均，和正式评分的逐身份 P10 分列。',
                  '|几何中的特征处理|26 类正确数|两台接收机|旧类 / 60|新增 / 200|间隔 P10|11 类正确数|',
                  '|---|---:|---|---:|---:|---:|---:|',
                  '|合并签名，含 FFT（R74）|182|90、92|46|136|−0.0761|1093|',
                  '|合并签名，去掉 FFT|183|88、95|46|137|−0.0845|1082|',
                  '|三路分别计权，含 FFT|186|91、95|49|137|−0.0814|1099|',
                  '|三路分别计权，去掉 FFT（R76）|187|90、97|49|138|−0.0786|1104|',
                  '|逐路白化后融合|179|87、92|45|134|−0.0655|1101|',
                  '|七路均值与信号核做逐项乘积|184|89、95|50|134|−0.0669|1096|',
                  '|各路单独判别后合成距离|182|87、95|46|136|−0.0783|1099|',
                  '在线性内积下，三个单位签名拼接后除以 √3，其内积正好是三个核的均值。把三路分列等权改变了签名总权重。末轮这一因素在有无 FFT 时均多答对 4 条；移除 FFT 只多答对 1 条，在短任务下影响方向还会变化。逐路白化与乘积能减轻部分下尾重叠，但末轮新增身份识别较弱。所有比较采用相同物理折、冻结映射与信号核。'])
    return parts


def concord_rows(root):
    try:
        from .scalr_exchange_report import analyze
    except ImportError:
        from scalr_exchange_report import analyze
    tasks=[('R74','开发','20261227-phase2-scalr-concord-mix03-s2026092701-r74'),('R75','复验','20261227-phase2-scalr-concord-mix02-s2026092702-r75')]
    parts=['## 四视图距离与 PAMF 分支',
           '[交互对比与误判去向](SCALR_CONCORD_20261227.html) · [注册与距离接口](SCALR_REGISTRATION_20261226.md#r74-四视图原型) · [支持留一](SCALR_CONCORD_REPLAY_20261227.csv) · [编号置换](SCALR_CONCORD_PERMUTATION_20261227.csv)',
           'R74 沿用 R70 的原始六类内部次序。原观测经过冻结 PAMF 后，联合相位、PAMF 多层、原始子带和时域波形四个核构建原型。白化与联合距离的首选相同且与相位辅助首选相异时，按两个候选的距离差调整组间竞争。K5、6→11→16→26 类，关闭恢复和拒识。',
           '|面板|分类方法|旧类 %|累计新增 %|H %|宏 F1 %|旧类损失（百分点）|损失 ≤ 5 的单元|',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    geo=[]
    flow=[]
    for tag,title,rid in tasks:
        path=root/'automation_reports/CV-SincNet'/rid
        d=analyze(path,'concord')[20]
        u=d['units']
        link='../automation_reports/CV-SincNet/'+rid
        for k,label in [('rephase','R70'),('exchange','R72'),('concord','R74')]:
            vals='|'.join(f'{d["table"][k][m]:.3f}' for m in ('old','new','H','f1','loss'))
            parts.append(f'|[{tag} {title}]({link}/report.md)|{label}|{vals}|'
                         f'{sum(r[k]["loss"]<=5 for r in u.values())}/{len(u)}|')
        for k,label in [('R72','R72'),('combined','R74')]:
            g=d['geom']['all'][k]
            geo.append(f'|[{tag}]({link}/results/geometry.csv)|{label}|{g["relative_gap"]:.4f}|'
                       f'{g["q10"]:.4f}|{g["nearest"]:.3f}|{g["agreement"]:.3f}|')
        hits=[sum(r['concord'][k]>r['rephase'][k] for r in u.values()) for k in ('old','new','H')]
        g=d['attr']
        f=d['flows']['concord']['original']
        flow.append(f'{tag} 的 {len(u)} 个配对单元中，R74 相对 R70 分别有 {hits[0]}、{hits[1]}、{hits[2]} 个单元的旧类、新类和 H 提高。'
                    f'旧类错到其他原始身份占 {f[1]:.3f}%，错到历史新增占 {f[2]:.3f}%，错到本批占 {f[3]:.3f}%。'
                    f'联合相位估计相对只用原始六类的旧类净差 {g["R74"]["net"]:+.3f} 个百分点。')
    parts.extend(['R75 的最近原型识别率提升 7.221 个百分点，P10 由 −0.1137 改善至 −0.0591。相对 R70，累计新增和 H 各提高 0.098、0.043 个百分点，旧类回落 0.029 个百分点。首批旧类保持率 94.982%，未通过 95% 下限，保留 R70 为稳定性基线。复验上，辅助白化分类器共享估计的组别贡献为 +2.457 个百分点，R74 为 −0.004。排序贡献从 +1.394 降至 +0.161，说明辅助收益主要受完整分类路径的竞争规则和已有强判别信息限制。','|面板|原型|相对间隔|间隔 P10|最近原型识别率 %|与 R74 首选一致率 %|',
                  '|---|---|---:|---:|---:|---:|',*geo,*flow,
                  '间隔为（最近异类距离 − 本类距离）除以两者之和。负的 P10 表示尾部仍有重叠。已知类间隔用于诊断，未知拒识需要单独评测。两支持池可能重复使用部分采集记录。',
                  '### PAMF 原生分支的支持集消融',
                  '[逐接收机与分支记录](SCALR_PAMF_BRANCHES_20261227.csv)。仅在开发组 P01 的 260 条物理支持记录上，每类轮流留一，其余四条拟合。末轮距离与顺序无关，每条记录仅计一次。替换项只涉及几何中的 PAMF 核，保留相位、子带和波形核。',
                  '|距离中的 PAMF 项|接收机 1 正确数|接收机 2 正确数|合计识别率|',
                  '|---|---:|---:|---:|',
                  '|移除这一项|81|93|66.92%|','|R74 多层组合|90|92|70.00%|',
                  '|七路等权|90|97|71.92%|','|七路按支持相关性收缩加权|89|98|71.92%|',
                  '|相位和 PAMF 核乘积|89|95|70.77%|',
                  '等权组合分开处理三个 SIG-TIME 描述、融合表示、时间、频谱和功放局部表示。独立 FFT 摘要留在 R74 对照。逐一移去上述七路，正确数从 187 变为 185、182、186、185、186、182、186。频谱独立只有 46 条正确，和其他分支互补。相对 R74 的 5 条净增全来自第二台接收机。直接替换完整分类器的距离，三种顺序累计新增正确数从 427/600 降至 425/600。顺序之间重复使用记录，以上属开发证据。'])
    return parts


def exchange_rows(root):
    try:
        from .scalr_exchange_report import analyze
    except ImportError:
        from scalr_exchange_report import analyze
    tasks=[('R72','开发','20261227-phase2-scalr-exchange-mix03-s2026092701-r72'),('R73','复验','20261227-phase2-scalr-exchange-mix02-s2026092702-r73')]
    parts=['## R70 后续的共享信息与类间距离',
           '[交互分析](SCALR_EXCHANGE_20261227.html) · [原型距离与拒识接口](SCALR_REGISTRATION_20261226.md#r72-双映射判别与原型距离) · [支持留一](SCALR_EXCHANGE_REPLAY_20261227.csv) · [标签置换](SCALR_EXCHANGE_PERMUTATION_20261227.csv)',
           'R72 同时计算旧类估计和联合估计两路分数。用白化核空间与正则化类别嵌入的联合距离修正旧类排序，在两路意见不同或历史新增与本批竞争时有界调整组间分差。R73 为同一算法在 MIX02 两池五接收机上的复验。原观测、每类五条支持、末轮 26 类，拒识关闭。',
           '|运行|方案|末轮旧类|累计新增|H|宏 F1|旧类损失|低于 5 或等于 5 的单元|',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    effects=[]
    geometry=[]
    changes=[]
    for tag,title,rid in tasks:
        path=root/'automation_reports/CV-SincNet'/rid
        data=analyze(path)[20]
        units=data['units']
        a,b=[data['table'][key] for key in ('rephase','exchange')]
        link='../automation_reports/CV-SincNet/'+rid
        for key,label in [('rephase','R70'),('exchange','R72')]:
            t=data['table'][key]
            vals='|'.join(f'{t[k]:.3f}' for k in ('old','new','H','f1','loss'))
            parts.append(f'|[{tag} {title}]({link}/report.md)|{label}|{vals}|'
                         f'{sum(row[key]["loss"]<=5 for row in units.values())}/{len(units)}|')
        h=data['held']
        g=data['attr']
        effects.append(f'|[{tag}]({link}/results/attribution.csv)|{h["delta"]:+.3f}|{h["median"]:+.3f}|'
                       f'{g["plain"]["net"]:+.3f}|{g["white"]["net"]:+.3f}|{g["R70"]["net"]:+.3f}|{g["R72"]["net"]:+.3f}|')
        for key,label in [('local','原局部距离'),('raw','未白化原型'),('white','白化空间'),('embedding','判别嵌入'),('combined','联合原型')]:
            v=data['geom']['all'][key]
            geometry.append(f'|[{tag}]({link}/results/geometry.csv)|{label}|{v["relative_gap"]:.4f}|{v["q10"]:.4f}|'
                            f'{v["nearest"]:.3f}|{v["agreement"]:.3f}|')
        hits=[sum(r['exchange'][k]>r['rephase'][k] for r in units.values()) for k in ('old','new','H')]
        changes.append(f'{tag} 相对 R70 的旧类、新类、H 变化分别为 {b["old"]-a["old"]:+.3f}、'
                       f'{b["new"]-a["new"]:+.3f}、{b["H"]-a["H"]:+.3f} 个百分点，'
                       f'{len(units)} 个单元中分别有 {hits[0]}、{hits[1]}、{hits[2]} 个改善。'
                       f'提前启用增强起点时，R72 的旧类损失为 {data["table"]["exchange_start"]["loss"]:.3f} 个百分点。')
    parts.extend(changes)
    parts.append('R73 在全部 10 个单元提高了新类召回。首批旧类保持率 94.475%，距 95% 下限差 0.525 个百分点，因此没有通过 P0，继续保留 R70 为主基线。R72 的新增原型距离作为独立接口保留，未据本次评分改选消融或重新调整阈值。')
    parts.extend(['### 估计范围与决策路径',
        '相同分类支持下，先改变估计域信息的身份集合，再改变辅助读出和融合。各列为联合相对仅旧类估计的旧类宏召回差，单位为百分点。第一列及中位数来自排除被测旧身份后 3 对 23 个估计身份的对照。其余列为 6 对 26 个身份。两种估计范围的增量没有直接换算关系。',
        '|面板|留出纯核岭|折差中位数|全部身份纯核岭|加入白化混合|完整 R70|完整 R72|',
        '|---|---:|---:|---:|---:|---:|---:|',*effects,
        '复验中，纯核岭按全部原六类估计时的增益为 3.536 个百分点，加入白化后为 3.851。完整 R70 使用更强的起点，且组内重排直接保留当前组峰值。辅助核的组别贡献由 2.457 缩至 0.002，排序贡献由 1.394 缩至 0.160。R72 允许分歧时改变组间决策，联合估计的净增益为 0.217 个百分点，其中排序贡献 0.214，组别贡献仍只有 0.003。这个差值描述联合估计相对各自对照的作用，完整 R72 旧类平均召回仍低于 R70。',
        '### 类间距离与已知类识别',
        '本类距离为 p，最近错误类别的距离为 q，相对间隔为 (q−p)/(q+p)。第十百分位先在各身份内计算，再对身份和单元等权平均。最近距离识别采用独立的最近类别规则，与实际闭集首选的表现分开报告。',
        '|面板|度量|平均相对间隔|间隔 P10|最近距离识别率 %|与主判别一致率 %|',
        '|---|---|---:|---:|---:|---:|',*geometry,
        '相对原局部距离，复验组联合原型距离的平均相对间隔从 0.0769 提高到 0.1358，但第十百分位从 −0.0963 降到 −0.1137。弱样本仍有错类靠近问题。几何改善不直接代表未知类拒识改善。',
        '开发支持留一的旧类增益集中在一个身份上。每一版均使用统一规则，正式评分后再统计单个发射机对结论的影响。未读未知类样本，未用查询选择阈值或从消融中重选主版。'])
    return parts


def rephase_rows(root):
    runs=[('R70','MIX03','20261227-phase2-scalr-rephase-mix03-s2026092701-r70'),('R71','MIX02','20261227-phase2-scalr-rephase-mix02-s2026092702-r71')]
    parts=['## 新增支持与旧类纠错',
           '[交互比较](SCALR_REPHASE_20261227.html) · [数学模型和单条接口](SCALR_REGISTRATION_20261226.md#r70-共享相位估计与可选旧类纠错) · [注册支持回放](SCALR_REPHASE_REPLAY_20261227.csv)',
           'R70 在 R64 基础上用同接收机已注册支持估计相位残差模板和同类离散尺度。可独立关闭旧类重排。R71 是同一算法在两池五台开发外接收机上的复验。每类五条支持，初始六类，依次新增 5、5、10 类。两组均使用原始观测，闭集拒识关闭，映射只从当轮及以前的支持拟合。',
           'B 是起点，R 限定在原六类内判别，C 允许全部 26 类竞争。负的 B−R 表示内部纠错多于误改，负的 B−C 才是最终负损失。召回与 H 用百分数，损失和变化用百分点。先在单元内按身份等权，再在面板内对单元等权。',
           '|面板|方案|B|R|C|累计新类|H|宏 F1|内部损失 B−R|跨组挤出 R−C|最终损失 B−C|',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    bullets=[]
    effects=[]
    for tag,ep,rid in runs:
        dest='../automation_reports/CV-SincNet/'+rid
        folder=root/'automation_reports/CV-SincNet'/rid/'results'
        def load(filename):
            with (folder/filename).open(encoding='utf-8-sig') as f:
                return list(csv.DictReader(f))
        table={r['arm']:r for r in load('summary.csv') if r['n']=='20'}
        v=json.loads((folder/'verdict.json').read_text(encoding='utf8'))['S0Q0']
        for arm,label in [('revision','R64'),('phase_off','关闭旧类纠错'),('phase_old','仅旧类估计辅助映射'),
                          ('rephase','联合估计'),('phase_start','提前增强起点')]:
            row=table[arm]
            values=[float(row[m]) for m in ('B','R','old','new','H','f1','internal','displacement','loss')]
            parts.append(f'|[{tag} {ep}]({dest}/report.md)|{label}|'+'|'.join(f'{x:.3f}' for x in values)+'|')
        d=v['delta64']
        cells=[r for r in load('units.csv') if r['n']=='20' and r['arm']=='rephase']
        fixes=[r for r in load('old_repair.csv') if r['n']=='20' and r['arm']=='rephase'
               and r['origin']=='revision' and r['target']=='R']
        bullets.append(f'{tag} 相对 R64，旧类 {d["old"]:+.3f}，新类 {d["new"]:+.3f}，H {d["H"]:+.3f}。'
                       f'原始起点下 {sum(float(r["loss"])<=5 for r in cells)}/{len(cells)} 个单元损失不超过 5 个百分点，'
                       f'{sum(float(r["loss"])<0 for r in cells)} 个单元为负。仅在旧类间判别，'
                       f'纠正 {sum(int(r["fixed"]) for r in fixes)} 条，误改 {sum(int(r["broken"]) for r in fixes)} 条。'
                       f'[逐单元对错变化]({dest}/results/old_repair.csv)。')
        e=v['shared_delta']
        effects.append(f'|[{tag}]({dest}/results/heldout.csv)|{e["old"]:+.3f}|{e["new"]:+.3f}|{e["H"]:+.3f}|'
                       f'{v["heldout"]:+.3f}|{v["heldout_batch"]:+.3f}|')
    parts.extend(bullets)
    parts.append('R71 的十个复验单元中，旧类内部召回有 8 个高于起点，全部类别竞争后的旧类召回有 9 个优于 R64，新类有 2 个优于 R64，H 有 5 个提高。相对 R64，历史新增提高 0.190 个百分点，最后一批下降 0.653 个百分点。首批旧类保持率为 95.002%，接近 95% 的 P0 下限。尚未实现末轮负损失或可靠的新类提升。')
    parts.extend(['### 新身份的独立贡献',
        '前三个差值比较完整判别器中新旧联合与仅用旧类估计辅助映射的结果。后两列是把被测旧身份移出域估计后，保持分类支持相同的辅助核岭对照。前者衡量新增支持在当前系统里的边际作用，后者衡量独立度量能否跨身份迁移。两者的增益应分开解释。',
        '|面板|完整旧类差|完整新类差|完整 H 差|留出旧类差|本批差|',
        '|---|---:|---:|---:|---:|---:|',*effects,
        '与只用旧类估计辅助映射相比，R71 完整判别的旧类提高覆盖 7/10 个单元，开发组的平均旧类差则接近零。在复验组逐一移去一个发射机的评分权重，25/26 次旧类差为正，最小值为 −0.017 个百分点。支持跨身份迁移的证据主要来自辅助核，整体提升较小。',
        '两组都有历史对照曝光。预先固定主版和扩展条件，全量预测固定后独立接入真值。原始侧沿用 R42 的冻结源映射，历史源端桥接训练含双路配对，本轮没有调用 DURA。不同支持池和注册顺序可能共享物理记录。未做 LoRa 实验。',
        '在两个开发接收机的[支持内身份排除](SCALR_REPHASE_DONORS_20261227.csv)中，同一 26 类四样本分类器对留出的 60 条旧类支持，辅助映射仅从其他旧类估计时正确 43 条，加入全部新增支持后 45 条，只改变尺度估计时 47 条。'
        '在[完整顺序回放](SCALR_REPHASE_SCALE_20261227.csv)中，只更新尺度的旧类正确数为 161，对照为 165，累计新增为 424 对 423。单项改善未稳定转化成完整判别的增益。回放重用了支持样本，不作独立评测。'])
    return parts


def receiver_summary(root,runs):
    from statistics import mean
    grouped={}
    for tag,ep,arm,rid in runs:
        if tag not in ('R65','R66','R67','R69'):
            continue
        folder=root/'automation_reports/CV-SincNet'/rid/'results'
        with (folder/'units.csv').open(encoding='utf-8-sig') as f:
            units={(r['pool'],r['rx'],r['arm']):r for r in csv.DictReader(f) if r['n']=='20'}
        for (pool,rx,key),r in units.items():
            if key!=arm:
                continue
            ref=units[pool,rx,'endorse']
            prev=units[pool,rx,'periodic' if arm=='revision' else 'revision']
            if int(prev['count'])!=int(r['count']) or abs(float(r['B'])-float(prev['B']))>1e-9:
                raise ValueError('Unmatched query counts or baseline recall')
            delta={k:float(r[k])-float(ref[k]) for k in ('old','new','H')}
            delta['loss']=float(r['loss'])
            delta['change']=float(r['loss'])-float(prev['loss'])
            grouped.setdefault(('R64' if arm=='revision' else 'R68',rx),[]).append(delta)
    content=['### 按接收机汇总复验',
             'R64 每台接收机覆盖三个面板各两个池，R68 每台只覆盖 MIX02 的两个池。召回与 H 相对同条件 R57，损失变化相对直接前一版。R64 的前一版是 R60，R68 的前一版是 R64。仅在评分后按接收机统计，所有接收机采用同一算法。',
             '|算法|接收机|单元数|旧类差|累计新增差|H 差|平均损失|损失变化|损失达标|',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for (label,rx),values in sorted(grouped.items()):
        avg=[mean(v[k] for v in values) for k in ('old','new','H','loss','change')]
        hits=sum(v['loss']<=5 for v in values)
        content.append(f'|{label}|{rx}|{len(values)}|{avg[0]:+.3f}|{avg[1]:+.3f}|{avg[2]:+.3f}|'
                       f'{avg[3]:.3f}|{avg[4]:+.3f}|{hits}/{len(values)}|')
    return content


def method_changes(root,runs):
    from statistics import mean
    rows=[]
    for tag,ep,arm,rid in runs:
        if arm not in ('revision','quorum'):
            continue
        ref,name=('periodic','R60') if arm=='revision' else ('revision','R64')
        folder=root/'automation_reports/CV-SincNet'/rid/'results'
        with (folder/'devices.csv').open(encoding='utf-8-sig') as f:
            raw=[r for r in csv.DictReader(f) if r['arm'] in (ref,arm)]
        old={r['tx'] for r in raw if r['n']=='0'}
        new={r['tx'] for r in raw if r['n']=='20'}-old
        data={(r['pool'],r['rx'],r['arm'],r['tx']):float(r['recall']) for r in raw if r['n']=='20'}
        units=sorted({(p,x) for p,x,m,t in data})
        def paired(omit):
            delta=[]
            for p,x in units:
                def value(m):
                    a=mean(data[p,x,m,t] for t in sorted(old-{omit}))
                    b=mean(data[p,x,m,t] for t in sorted(new-{omit}))
                    return a,b,2*a*b/(a+b)
                delta.append(tuple(a-b for a,b in zip(value(arm),value(ref),strict=True)))
            return tuple(mean(z) for z in zip(*delta,strict=True))
        full=paired(None)
        other=[paired(t) for t in sorted(old|new)]
        with (folder/'verdict.json').open(encoding='utf8') as f:
            saved=json.load(f)['S0Q0']['delta'+name[1:]]
        if max(abs(x-saved[k]) for x,k in zip(full,('old','new','H'),strict=True))>1e-7:
            raise ValueError('Matched TX means disagree with scorer')
        rows.append(f'|{tag} 对 {name}|{ep}|{full[0]:+.3f}|{full[1]:+.3f}|{full[2]:+.3f}|'
                    f'{min(x[0] for x in other):+.3f}|{min(x[2] for x in other):+.3f}|'
                    f'{sum(x[2]>0 for x in other)}/{len(other)}|')
    return [
        '### 新增机制的独立贡献',
        '对照改用直接前一版，保持相同的初始六类分数。各列均为百分点差。逐一剔除发射机仅改变评分权重，竞争类别和已冻结预测保持原样。该检查同时给出最小旧类增益，便于判断降损是否集中在单一身份。不同任务间的增益分别解释。',
        '|运行与对照|面板|旧类差|新增差|H 差|剔除后最小旧类差|剔除后最小 H 差|剔除后 H 提高|',
        '|---|---|---:|---:|---:|---:|---:|---:|',
        *rows
    ]


def matched_comparison(root,runs):
    from statistics import mean
    table=[]
    by_run={}
    for tag,ep,arm,rid in runs:
        folder=root/'automation_reports/CV-SincNet'/rid/'results'
        with (folder/'units.csv').open(encoding='utf-8-sig') as f:
            rows=[r for r in csv.DictReader(f) if r['n']=='20']
        by_run[tag]=rows
    def add(name,group,methods):
        for method,label in methods:
            rows=[r for run in group for r in by_run[run] if r['arm']==method]
            cols=[mean(float(r[k]) for r in rows) for k in ('B','old','new','H','f1','loss')]
            count=sum(float(r['loss'])<=5 for r in rows)
            table.append('|'+name+'|'+label+'|'+'|'.join(f'{v:.3f}' for v in cols)+f'|{count}/{len(rows)}|')
    trio=[('endorse','R57'),('periodic','R60'),('revision','R64')]
    latest=trio+[('quorum','R68')]
    add('开发两单元',['R68'],latest)
    add('复验三十单元',['R65','R66','R67'],trio)
    if 'R69' in by_run:
        add('MIX02 复验子集',['R69'],latest)
    return [
        '### 各自起点与末轮表现',
        '**R64 在三组复验中保留了相对 R57 的平均新旧类增益，旧类损失仍高于 5 个百分点。** R68 的两台开发接收机平均损失为 3.787 个百分点，但 1-1 为 5.067，14-7 为 2.507。后者的累计新增比 R57 低 0.125 个百分点。开发平均达到严格条件，两个单元均有单项缺口。',
        '每类 5 条支持，依次新增 5、5、10 类。H 是原始六类和累计新增二十类宏召回的调和均值。先按单元计算，再对单元等权平均。损失用本方法起点减末轮旧类召回，单位为百分点。最后一列统计损失不超过 5 个百分点的单元。',
        '|条件|方法|起点|末轮旧类|累计新增|H|宏 F1|旧类损失|达标单元|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
        *table,
        'R64 在 R65 至 R67 的 30 个单元中全部提高了相对 R57 的 H，27 个同时提高了新旧类召回，10 个旧类损失达到目标。R64 相对 R60 旧类提高 0.739 个百分点，累计新增回落 0.391 个百分点。相对 R57 的历史新增召回下降 0.146 个百分点，末批提高 1.474 个百分点。三组中，加入新增支持后对留出旧身份的单项域估计作用分别为 −0.243、+0.302、+0.272 个百分点，方向并不一致。',
        '三十个单元来自三个模型种子及对应的不同注册顺序、两个物理池、五台开发外接收机，部分记录重复。开发和复验分表解释，MIX02 属于上面三组之一。历史参考的源端桥接训练曾包含原始与恢复配对。本次只加载原始侧投影，注册与预测均未调用 DURA。所有候选只用开发支持留一筛查，正式评分未用于调参。',
        'R69 是 R68 的固定复验。与同一批查询上的 R64 相比，R68 的损失少 0.393 个百分点，累计新增少 0.366 个百分点，H 少 0.035 个百分点。相对 R57 有 7 个单元同时提高新旧类召回，4 个单元旧类损失达标，两项交集为 1 个单元。R68 只在一个复验面板上评测，其他两组没有 R68 的结果。',
        '在 [R69 预登记消融](../automation_reports/CV-SincNet/20261227-phase2-scalr-quorum-mix02-s2026092702-r69/report.md) 中，单独做三路核对相对 R64 的旧类召回提高 0.396 个百分点，累计新增下降 0.160 个百分点，H 提高 0.083 个百分点。单独重排没有降低旧类损失，累计新增下降 0.210 个百分点。重排在开发面板的轻微正收益未复现。保留预先指定的主版，消融只作机制说明。',
        *method_changes(root,runs),
        *receiver_summary(root,runs),
        '### 分任务与单一身份影响'
    ]


def periodic_rows(root):
    runs=[
        ('R60','MIX03','periodic','20261226-phase2-scalr-periodic-mix03-s2026092701-r60'),
        ('R61','MIX08','periodic','20261226-phase2-scalr-periodic-mix08-s2026092703-r61'),
        ('R62','MIX01','periodic','20261226-phase2-scalr-periodic-mix01-s2026092704-r62'),
        ('R63','MIX02','periodic','20261226-phase2-scalr-periodic-mix02-s2026092702-r63'),
        ('R64','MIX03','revision','20261226-phase2-scalr-revision-mix03-s2026092701-r64'),
        ('R65','MIX08','revision','20261226-phase2-scalr-revision-mix08-s2026092703-r65'),
        ('R66','MIX01','revision','20261226-phase2-scalr-revision-mix01-s2026092704-r66'),
        ('R67','MIX02','revision','20261226-phase2-scalr-revision-mix02-s2026092702-r67'),
        ('R68','MIX03','quorum','20261227-phase2-scalr-quorum-mix03-s2026092701-r68'),
        ('R69','MIX02','quorum','20261227-phase2-scalr-quorum-mix02-s2026092702-r69'),
    ]
    parts=['## R57 后续的通用判别研究',
           '[按接收机和发射机查看比较](SCALR_R57_20261226.html) · [周期回放](SCALR_PERIODIC_REPLAY_20261226.csv) · [原始标签置换](SCALR_LABEL_PERMUTATION_20261226.csv) · [R68 支持回放](SCALR_QUORUM_REPLAY_20261227.csv) · [三版标签置换](SCALR_QUORUM_PERMUTATION_20261227.csv)',
           'R60 由当前注册支持的自相关和相干性估计周期及可用时间位置，两个相位尺度分别与频带核联合求解。R64 在此基础上保护被适应改变的旧类判断。R68 进一步分开新组内部排序与旧类保护，主版在正式查询前固定。发射机没有单独的参数、规则或阈值。主结果限 WiSig 原始单条接收观测。',
           *matched_comparison(root,runs),
           '差值均为本版减同单元 R57 的百分点差。先在单元内对身份等权，再在任务内对单元等权。H 最小差是分别剔除一个发射机的评分权重、重算 H 后的最小增益。该检查保留相同的预测和竞争类别。旧损由每个版本自己的起点减去末轮旧类召回，随起点提高而增大的情况单独报告。',
           '|实验|任务|起点差|旧类差|累计新增差|H 差|宏 F1 差|R57 旧损|本版旧损|H 最小差|H 改善单元|严格目标|',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for tag,ep,arm,rid in runs:
        out=root/'automation_reports/CV-SincNet'/rid/'results'
        v=json.loads((out/'verdict.json').read_text(encoding='utf8'))['S0Q0']
        with (out/'summary.csv').open(encoding='utf-8-sig') as f:
            s={r['arm']:r for r in csv.DictReader(f) if r['n']=='20'}
        with (out/'units.csv').open(encoding='utf-8-sig') as f:
            u={(r['pool'],r['rx'],r['arm']):r for r in csv.DictReader(f) if r['n']=='20'}
        flags=[float(q['H'])>float(u[p,rx,'endorse']['H']) for (p,rx,k),q in u.items() if k==arm]
        d=v['delta57']
        yes='达到' if v['strict'] else '未达到'
        ref='../automation_reports/CV-SincNet/'+rid
        parts.append(f'|[{tag}]({ref}/report.md)|[{ep}]({ref}/comparison.html)|{d["B"]:+.3f}|{d["old"]:+.3f}|'
                     f'{d["new"]:+.3f}|{d["H"]:+.3f}|{d["f1"]:+.3f}|{float(s["endorse"]["loss"]):.3f}|'
                     f'{v["loss"]:.3f}|{min(v["omitted_h"].values()):+.3f}|{sum(flags)}/{len(flags)}|{yes}|')
    parts += ['严格目标同时要求 H 提高，原始旧类和累计新增召回不低于 R57，任意一次剔除后 H 差为正，且旧类损失不超过 5 个百分点。单元数量按物理池和接收机的组合统计，多个任务使用相同接收机并有采集重合。',
              'MIX03 的两台接收机用于支持内开发。MIX08、MIX01 在两池五台开发外接收机上分别使用 03、04 种子和已有冻结预测。MIX02 使用 02 种子，在 R63 中从同一批支持重新建立 R57 和 R60。各方案从前缀支持拟合后逐条预测，不在查询间传递统计量。',
              '两折域估计另行排除被测身份，再使用等量分类支持。该诊断和逐一剔除评分权重回答不同问题。计数与逐身份变化可从各行报告查看。']
    return parts


def coherent_rows(root):
    panels = [
        ('R54 开发','20261226-phase2-scalr-coherent-mix03-s2026092701-r54'),
        ('R55 同划分','20261226-phase2-scalr-coherent-mix08-s2026092703-r55'),
        ('R56 跨种子','20261226-phase2-scalr-confirm-coherent-mix01-s2026092704-r56'),
        ('R57 开发','20261226-phase2-scalr-endorse-mix03-s2026092701-r57'),
        ('R58 同划分','20261226-phase2-scalr-endorse-mix08-s2026092703-r58'),
        ('R59 跨种子','20261226-phase2-scalr-endorse-mix01-s2026092704-r59'),
    ]
    lines = ['## R52 的多延迟优化',
             '[按接收机和注册阶段比较](SCALR_R52_20261226.html) · [仅支持样本的留一回放](SCALR_COHERENT_REPLAY_20261226.csv)',
             'R54 以 R52 为固定对照，保留相同的六类起点和历史内部排序。从一条原始接收记录中合并四个延迟的相位，联合比较相位与局部频带。对原六类和历史新增分别核对冻结头预测与相位排名。R57 在同样的核上增加旧类保护，要求冻结源头和当前接收机多层局部读出共同支持上一轮的首选。',
             '目标按末轮原始六类宏召回损失不超过 5 个百分点、累计 20 个新类的宏召回不低于匹配 R52 判断。下表同时给出等权平均和逐单元达标数。召回率按百分数，其余差值和损失按百分点。',
             '|面板|R52 旧损|本版旧损|R52 新类|本版新类|新类差|H 差|宏 F1 差|新旧均改善|达标单元|平均达标|',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for tag,rid in panels:
        arm='endorse' if tag[:3] in ('R57','R58','R59') else 'coherent'
        out=root/'automation_reports/CV-SincNet'/rid/'results'
        v=json.loads((out/'verdict.json').read_text(encoding='utf8'))['S0Q0']
        with (out/'summary.csv').open(encoding='utf-8-sig') as f:
            rows={r['arm']:r for r in csv.DictReader(f) if r['n']=='20'}
        with (out/'units.csv').open(encoding='utf-8-sig') as f:
            cells={(r['pool'],r['rx'],r['arm']):r for r in csv.DictReader(f) if r['n']=='20'}
        a,b=rows['cycle'],rows[arm]
        pair=[(cells[p,r,'cycle'],z) for (p,r,m),z in cells.items() if m==arm]
        good=sum(float(y['loss'])<=5 and float(y['new'])>=float(x['new']) for x,y in pair)
        both=sum(float(y['loss'])<float(x['loss']) and float(y['new'])>float(x['new']) for x,y in pair)
        d=v['delta52']
        ref='../automation_reports/CV-SincNet/'+rid
        status='是' if v['strict'] else '否'
        lines.append(f'|[{tag}]({ref}/report.md)|{float(a["loss"]):.3f}|{float(b["loss"]):.3f}|'
                     f'{float(a["new"]):.3f}|{float(b["new"]):.3f}|{d["new"]:+.3f}|{d["H"]:+.3f}|'
                     f'{d["f1"]:+.3f}|{both}/{len(pair)}|{good}/{len(pair)}|{status}|')
    lines += ['R57 的两组十单元复验都满足平均损失不超过 5 个百分点且累计新类不下降的目标。MIX08 由 8.400 降至 4.955 个百分点，MIX01 由 5.871 降至 3.749 个百分点。相对 R52，两组新类召回分别提高 1.164 和 1.524 个百分点。20 个配对单元的新旧类均提高，15 个单元达到严格目标。分面板统计，未合并为 20 台独立接收机。',
              'R54 保留更多新类召回。R57 相对 R54 用 0.652 和 0.658 个百分点的累计新类召回换得旧类损失再降低 0.258 和 0.177 个百分点。单看第二批新加入的 5 个身份，R57 在两组中较 R52 分别下降 0.360 和 0.520 个百分点。每个阶段的累计新增和末轮历史新增仍高于 R52。',
              '各单元的旧类损失仍有差异。MIX08 中 P02 的 2-1、7-14、8-8 及 P03 的 7-7 超过 5 个百分点，MIX01 中为 P03 的 7-14。原始身份 6-15 的平均损失在两个面板中均最高，分别为 14.889 和 8.494 个百分点。各项结果只用于报告，未用于按身份或接收机设定规则。']
    lines.append('R54 以 P01 MIX03 支持进行开发。R55 用 P02、P03 的 MIX08 和 03 种子，逐行引用 R53 同条件预测。R56 换用 MIX01 和 04 种子，逐行重建两套读出。各面板在开发测试前固定。R57、R58 和 R59 分别在 R54、R55 和 R56 的同一划分上复验双重核对。不同任务使用相同的五台复验接收机，历史基准存在采集重合。')
    return lines


def band_free_rows(root):
    panel = [
        ('R50 开发','witness','20261226-phase2-scalr-witness-mix03-s2026092701-r50'),
        ('R51 复验','witness','20261226-phase2-scalr-confirmwitness-mix07-s2026092704-r51'),
        ('R52 开发','cycle','20261226-phase2-scalr-cycle-mix03-s2026092701-r52'),
        ('R53 复验','cycle','20261226-phase2-scalr-confirm-cycle-mix08-s2026092703-r53'),
    ]
    lines = ['## R48 band_free 的后续优化',
             '[逐接收机交互对比](SCALR_BAND_FREE_20261226.html)',
             '每行只与同一批物理查询上的 band_free 比较。前后两列损失来自相同的六类起点。新类指标覆盖累计注册的全部 20 类，H 逐单元计算后取均值。召回和 H 以 % 计，损失及差值为百分点，降损比例为相对百分比。正的降损比例表示改善。',
             '|运行|主版|单元|原损失|新损失|降损比例|基线新类召回|新类召回|新类差|H 差|原旧与新增同时改善|主方案判据|',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for label,method,rid in panel:
        path = root/'automation_reports/CV-SincNet'/rid/'results'
        if not (path/'verdict.json').exists():
            continue
        with (path/'summary.csv').open(encoding='utf-8-sig') as f:
            s = {r['arm']:r for r in csv.DictReader(f) if r['n']=='20'}
        with (path/'units.csv').open(encoding='utf-8-sig') as f:
            u = {(r['pool'],r['rx'],r['arm']):r for r in csv.DictReader(f) if r['n']=='20'}
        paired = [(v,u[p,rx,'band_free']) for (p,rx,key),v in u.items() if key==method]
        both = sum(float(x['loss'])<float(y['loss']) and float(x['new'])>float(y['new']) for x,y in paired)
        v = json.loads((path/'verdict.json').read_text(encoding='utf-8'))['S0Q0']
        a,b = s['band_free'],s[method]
        old,new = float(a['loss']),float(b['loss'])
        ref = '../automation_reports/CV-SincNet/'+rid
        decision = '通过' if v['extend'] else '未通过'
        lines.append(f'|[{label}]({ref}/report.md)|[{method}]({ref}/comparison.html)|{len(paired)}|'
                     f'{old:.3f}|{new:.3f}|{100*(1-new/old):+.2f}%|{float(a["new"]):.3f}|{float(b["new"]):.3f}|'
                     f'{v["delta_free"]["new"]:+.3f}|{v["delta_free"]["H"]:+.3f}|{both}/{len(paired)}|{decision}|')
    lines += ['R51 在 MIX07 通过 P0。与同条件 band_free 相比，末轮累计新增提高 0.333 个百分点，旧类损失相对降低 3.10%，净多判对 737 条。十个单元累计新类均提高，七个单元同时降低了旧类损失。',
              'R53 在 MIX08 的十个单元都降低了旧类损失并提高了累计新增。末轮旧类损失从 9.735 降到 8.400 个百分点，相对降低 13.72%，新增提高 1.485 个百分点，净多判对 3,974 条。P0 只差旧类损失超过上限的 0.400 个百分点。',
              'R50 给局部频带匹配增加高阶核，再用多层身份读出核对前后两位候选。R52 从原始观测直接计算 80 点延迟相位，旧类的额外保护要求多层特征和延迟相位共同支持。两者保留原始 B 读出和每类 5 条的预算。',
              '开发均用 P01 MIX03。复验按各自预登记的其他接收机、两池和种子重建，R51 使用 MIX07 和 04 种子，R53 使用 MIX08 和 03 种子。主方案要求 P0 通过、旧损降低、累计新类下降至多 0.5 个百分点。R52 还要求 H 严格提高。开发测试有历史披露，跨面板的差异包含任务与种子变化。',
              '[注册支持内留一回放](SCALR_BAND_FREE_REPLAY_20261226.csv)仅供假设筛查。原顺序、交错顺序及固定随机顺序使用相同的支持，短序列也有重复，回放正确数按出现次数统计。正式预测前缀只使用截至当轮的本机支持。']
    return lines


def local_bands(root):
    rows = []
    for label,rid in [('R48 开发','20261226-phase2-scalr-subband-mix03-s2026092701-r48'),
                      ('R49 复验','20261226-phase2-scalr-confirm-subband-mix06-s2026092703-r49')]:
        folder = root/'automation_reports/CV-SincNet'/rid
        if not (folder/'results/vs_r43.csv').exists():
            continue
        ref = '../automation_reports/CV-SincNet/'+rid
        with (folder/'results/vs_r43.csv').open(encoding='utf-8-sig') as f:
            data = {r['metric']:r for r in csv.DictReader(f) if r['n']=='20'}
        vals = [f"{float(data['H'][k]):.3f}" for k in ('baseline','value')]
        vals += [f"{float(data[k]['change_pp']):+.3f}" for k in ('H','old','new','f1','floor')]
        vals += [f"{float(data['loss'][k]):.3f}" for k in ('baseline','value')]
        verdict = json.loads((folder/'results/verdict.json').read_text(encoding='utf-8'))['S0Q0']
        vals += [f"{min(verdict[k]):.3f}" for k in ('old','historical')]
        rows.append(f'|[{label}]({ref}/report.md)|'+'|'.join(vals)+f'|[分阶段]({ref}/results/vs_r43.csv) · [交互]({ref}/comparison.html)|')
    if not rows:
        return []
    return ['## R43 同条件改进试验',
            'R48 在 8 点和 16 点的重叠频带中计算归一化复投影，分别补充初始旧类和后续注册证据。R43 同时提供逐条重新计算的历史竞争分差。两方法接收相同的物理支持和查询，每身份 5 条，序列为 6、11、16、26 类。',
            '|实验|R43 H|R48 H|H 差|旧类差|新增差|宏 F1 差|最弱类差|R43 损失|R48 损失|原旧最低保持|历史新增最低保持|明细|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
            *rows,
            '预登记主版 R48 在 R49 通过独立 P0。十个单元的原旧、累计新增、闭集 H 和宏 F1 均超过同条件 R43。262,664 条末轮查询净多判对 6,126 条。旧类损失相对降低 11.16%，达到相对降损目标。H 相对提高 3.83%，距 73.526% 的目标还差 4.124 个百分点。两组正确保持仍未到 100%。',
            '低仰角城区 H 从 51.975% 升至 56.127%，仍为最弱场景。最弱设备召回均值仅增加 0.271 个百分点，十个单元中有五个单元该指标上升。7-14 的旧类累计损失为 9.854 个百分点，高于 8 个百分点的原面板要求。各单元损失和正负改判均保留。',
            'H 和保持率用百分数，变化与损失用百分点。目标表按各自匹配的 R43 重算，正向识别指标相对提高 10%，旧类损失相对降低 10%，两组相邻正确保持率均以 100% 为目标。原 P0 作为单独的阶段判据。',
            '开发用已公布的 P01/MIX03 两台接收机，模型种子 2026092701。独立复验用 P02、P03 的 MIX06，种子 2026092703，在五台开发外接收机上重建两个方法。两组仅在各自匹配行内比较，不跨面板相减。R49 与更早的历史研究存在采集来源重合。',
            '[支持回放](SCALR_ORDER_SUBBAND_20261226.csv)只包含注册支持内的分折诊断。R48 的本批正确数为 408/600，R43 为 400/600。两者原正确转错均为 22 条，分母分别是 588 和 576。']


def raw_panels(root):
    reports = root/'automation_reports/CV-SincNet'
    comparisons = [
        ('MIX04','2026092704','主版','20261226-phase2-scalr-confirm-spectral-mix04-s2026092704-r44'),
        ('MIX05','2026092702','配对对照','20261226-phase2-scalr-confirm-guard-mix05-s2026092702-r47'),
    ]
    rows,scene_rows = [],[]
    for episode,seed,role,rid in comparisons:
        folder = reports/rid/'results'
        if not (folder/'summary.csv').exists():
            continue
        with (folder/'summary.csv').open(encoding='utf-8-sig') as f:
            table = {(int(r['n']),r['arm']):r for r in csv.DictReader(f)}
        def metric(n,key,arm='spectral'):
            return float(table[n,arm][key])
        v = json.loads((folder/'verdict.json').read_text(encoding='utf-8'))['S0Q0']
        h = metric(20,'H')
        g = h-metric(20,'H','R42')
        p = h-metric(20,'H','parallel')
        m = min(metric(n,'added')-metric(n,'added','parallel') for n in (5,10,20))
        loss = metric(20,'loss')
        old = min(metric(n,'old_retention') for n in (5,10,20))
        history = min(metric(n,'historical_retention') for n in (10,20))
        passed = g>=1 and p>0 and m>=-.5 and loss<=8 and old>=95 and history>=90
        path = '../automation_reports/CV-SincNet/'+rid
        with (folder/'slices.csv').open(encoding='utf-8-sig') as stream:
            scenes = [r for r in csv.DictReader(stream) if r['axis']=='scene' and r['arm']=='spectral'
                      and r['path']=='S0Q0' and int(r['n'])==20]
        means = []
        for num in range(6):
            panel = [r for r in scenes if int(r['value'])==num]
            if len(panel)!=10:
                raise ValueError(f'Incomplete scene {episode}/{num}')
            means.append(sum(float(r['H_macro']) for r in panel)/len(panel))
        scene_rows.append(f'|[{episode}]({path}/results/slices.csv)|'+'|'.join(f'{x:.3f}' for x in means)+'|')
        cells = [metric(20,'old'),metric(20,'new'),h,g,p,m,loss,old,history,v['heldout'],v['heldout_batch']]
        rows.append(f'|[{episode}]({path}/report.md)|{seed}|{role}|'
                    +'|'.join(f'{z:.3f}' for z in cells)+'|'+('通过' if passed else '未过')+'|')
    if len(rows)!=2:
        return []
    return ['### 同一 R43 方法在两组原观测上的表现',
            '每行均为 P02、P03 的五台接收机，共十个单元。P0 按单元等权判定。每行自己匹配 R42 与 R13。两行有物理采集来源重合，且模型种子与信道同时变化。各差值为百分点，其余为百分数。表中最差本批相对 R13。',
            '|任务|种子|R43 角色|旧类|新增|H|对 R42|对 R13|最差本批|旧类损失|旧类保持|历史保持|留出域增益|本批域差|P0|',
            '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
            *rows,
            'R43 各场景末轮 H（%）只取 axis=scene。最弱的低仰角城区仍低于 53%。',
            '|面板|高仰角郊区|中仰角郊区|低仰角郊区|高仰角城区|中仰角城区|低仰角城区|',
            '|---|---:|---:|---:|---:|---:|---:|',*scene_rows,
            '在两个面板上，固定双谱核分类读出，仅增加新设备类内残差后，末轮各 20 折留出旧类增益全部为正。R43 的端到端 H 增益还包含判别器、历史排名保持与到达决策。旧类损失超过 5 个百分点的差距分别为 2.904、2.658 个百分点。两面板中分别只有 7、5 个单元单独达到旧类损失 8 个百分点的上限要求。',
            'MIX05 的预登记主版是 [R46 一致性保护](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-guard-mix05-s2026092702-r47/comparison.html)。相对同面板 R43，它在十个单元都提高了旧类召回，同时在十个单元都降低了累计新增召回。旧类损失降至 5.823 个百分点，首批相对 R13 降低 1.767 个百分点，未通过 P0。末轮原旧多对 1,749 条、累计新增少对 3,006 条，合计少对 1,257 条。R43 保持为已经过独立复验的方案，R42 仍为正式基准。']


def budget_rows(root):
    folder = root/'automation_reports/CV-SincNet/20261226-phase2-scalr-budget-order-mix03-s2026092701-r45'
    if not (folder/'results/verdict.json').exists():
        return []
    data = {}
    with (folder/'results/summary.csv').open(encoding='utf-8-sig') as stream:
        for r in csv.DictReader(stream):
            data[int(r['k']),int(r['n']),r['arm']] = r
    ref = '../automation_reports/CV-SincNet/'+folder.name
    parts = ['## 每类支持预算和身份到达顺序',
             f'[R45 报告]({ref}/report.md) · [曲线、分批遗忘和实际成本]({ref}/comparison.html) · [按设备查看]({ref}/results/devices.csv)',
             'P01/MIX03 开发面板，两接收机等权。每个 K 使用各自独立的官方划分。正序按 2、3、5、10 类进入，逆序在末轮完整支持上回放。分数用百分数，差值和损失用百分点。',
             '|K|N2 H|N5 H|N10 H|N20 H|末轮对 R42|逆序减正序|末轮旧类|末轮新增|宏 F1|最弱类|旧类损失|',
             '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in (1,5,10,20):
        last = data[k,20,'forward']
        h = float(last['H'])
        gain = h-float(data[k,20,'R42']['H'])
        order = float(data[k,20,'reverse']['H'])-h
        results = [f"{float(data[k,n,'forward']['H']):.3f}" for n in (2,5,10,20)]
        results += [f'{gain:+.3f}',f'{order:+.3f}']
        results += [f'{float(last[key]):.3f}' for key in ('old','new','f1','floor','loss')]
        parts.append(f'|{k}|'+'|'.join(results)+'|')
    parts.append('K1 为单样本条件岭和投影核组合。K5 使用 R43。K10、K20 分别按每类两组、四组互斥的五条记录平均全类得分。K5 的原到达顺序另在 R43 对照。不同 K 的支持与查询补集同时改变。')
    return parts


def render(root):
    data = [(tag,arm,label,records(root,key,tag)) for tag,key,arm,label in RUNS]
    data = [(tag,arm,label,item) for tag,arm,label,item in data if item]
    parts = ['# SCALR 共享域信息与连续注册实验',
             '**当前只使用受扰原观测 S0Q0。** 自 R30 起支持、查询均绕过恢复网络。历史恢复路径和对应独立复验单列保留。当前完整原观测 R42 参考 H 为 57.86%，各开发单元只与同条件对照比较。',
             '[研发经验和教训](SCALR_LESSONS_20261227.md)汇总可复用的机制、失败案例和数据检查。',
             *neighbor_rows(root),
             *align_rows(root),
             *contrast_rows(root),
             *reconcile_rows(root),
             *accord_rows(root),
             *renew_rows(root),
             *prism_rows(root),
             *concord_rows(root),
             *exchange_rows(root),
             *rephase_rows(root),
             *periodic_rows(root),
             *coherent_rows(root),
             *band_free_rows(root),
             *local_bands(root),
             '## R43 的原观测复验',
             'R43 的双谱核与历史排名保护在 [R44 十单元闭集联测](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-spectral-mix04-s2026092704-r44/report.md)通过独立 P0。K5、P02/P03、MIX04、模型种子 2026092704。末轮旧类 73.612%、新增 61.776%、H 67.081%。相对配对 R42 和 R13 提高 11.166、9.013 个百分点。最差一批新增仍领先 R13 2.872 个百分点。',
             '双谱核互补留出中，加入新类残差使末轮留出旧类提高 3.204 个百分点，本批下降 0.226 个百分点。旧类累计损失 7.904 个百分点，距 5 个百分点尚差 2.904 个百分点。五台接收机中有三台单独超过 8 个百分点，报告保留逐机差异。十个单元的 H 增益与完整基准均分分开计算。',
             *raw_panels(root),
             *budget_rows(root),
             *independent_rows(root),
             '## 原观测与历史开发结果',
             '开发实验均已完成独立评分。WiSig Full P01/MIX03，接收机 1-1、14-7，模型种子 2026092701，每台每类 5 条注册支持。两台接收机在 26 类阶段共 52,697 条查询。历史双路径实验的两条路径使用同一批记录。每个单元先算身份宏召回及其调和均值 H，两台等权汇总。各轮查询有重叠。',
             '表中 H、召回、保持率用百分数表示，损失及差值单位为百分点。保持率列取各相邻阶段均值中的最小值。按预先声明的主版汇总，具体处理路径、阶段、消融、逐设备与逐场景结果可从报告进入。',
             '|版本|方法|输入|旧类|新类|H|对 R42|对 R13|旧类损失|旧类最低保持|历史新增最低保持|最差本批差|P0|',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for path, route in [('S0Q0','原观测'),('S1Q1','DURA')]:
        for tag,arm,label,item in data:
            if tag=='R21':
                continue
            rid,rows,scores = item
            if path not in scores:
                continue
            last = rows[path,arm,20]
            v = scores[path]
            ref = '../automation_reports/CV-SincNet/'+rid
            parts.append(f'|[{tag}]({ref}/report.md)|[{label}]({ref}/comparison.html)|{route}|'
                         f'{float(last["old"]):.2f}|{float(last["new"]):.2f}|{v["H"]:.3f}|'
                         f'{v["gain42"]:+.3f}|{v["gain13"]:+.3f}|{v["loss"]:.3f}|'
                         f'{min(v["old"]):.3f}|{min(v["historical"]):.3f}|{min(v["batch"]):+.3f}|'
                         f'{"通过" if v["P0"] else "未通过"}|')
    raw = root/'automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-prefix-mix06-s2026092704-r33'
    if (raw/'results/verdict.json').exists():
        v = json.loads((raw/'results/verdict.json').read_text(encoding='utf-8'))['S0Q0']
        target = '../automation_reports/CV-SincNet/'+raw.name
        parts += ['', '## 原观测独立复验',
                  f'[R33 报告]({target}/report.md) · [分池查看]({target}/comparison.html)',
                  'R31 原版，P02 和 P03 的 MIX06，2-1 接收机，模型 2026092704。两个物理池共用一台接收机，末轮合计 52,609 条。'
                  f'末轮两单元等权 H {v["H"]:.3f}%，比同单元 R42、R13 和 R28 分别变化 {v["gain42"]:+.3f}、{v["gain13"]:+.3f}、{v["gain28"]:+.3f} 个百分点。'
                  f'B 到末轮旧类损失 {v["loss"]:.3f} 个百分点。旧类和历史新增最低保持为 {min(v["old"]):.3f}% 和 {min(v["historical"]):.3f}%，最差本批相对 R13 {min(v["batch"]):+.3f} 个百分点。'
                  f'独立 P0 {"通过" if v["P0"] else "未通过"}。',
                  f'两折波形度量消融中，联合估计较仅旧类估计的留出旧类变化为 {v["heldout"]:+.3f} 个百分点，本批变化为 {v["heldout_batch"]:+.3f} 个百分点。']
    grouped = root/'automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-quantile-mix07-s2026092703-r35'
    if (grouped/'results/verdict.json').exists():
        v = json.loads((grouped/'results/verdict.json').read_text(encoding='utf-8'))['S0Q0']
        target = '../automation_reports/CV-SincNet/'+grouped.name
        parts += ['', '### 分组约束的独立复验',
                  f'[R35 报告]({target}/report.md) · [逐单元视图]({target}/comparison.html)',
                  'R34 原版。P02 与 P03 的 MIX07，20-1 和 7-14，模型 2026092703。末轮四单元共 105,744 条受扰原观测。'
                  f'H 为 {v["H"]:.3f}%，相对 R42、R13、R31 分别变化 {v["gain42"]:+.3f}、{v["gain13"]:+.3f}、{v["gain31"]:+.3f} 个百分点。'
                  f'旧类损失 {v["loss"]:.3f} 个百分点，原旧与历史新增最低保持分别为 {min(v["old"]):.3f}% 和 {min(v["historical"]):.3f}%，最差本批相对 R13 {min(v["batch"]):+.3f} 个百分点。'
                  f'按预登记{"通过" if v["P0"] else "未通过"}独立 P0。',
                  f'固定波形度量读出的留出旧类增益为 {v["heldout"]:+.3f} 个百分点，本批变化 {v["heldout_batch"]:+.3f} 个百分点。']
    cumulative = root/'automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-survival-mix08-s2026092702-r37'
    if (cumulative/'results/verdict.json').exists():
        v = json.loads((cumulative/'results/verdict.json').read_text(encoding='utf-8'))['S0Q0']
        target = '../automation_reports/CV-SincNet/'+cumulative.name
        parts += ['', '### 累计预算独立复验',
                  f'[R37 报告]({target}/report.md) · [逐单元对比]({target}/comparison.html)',
                  'R36 原版。P02/P03 的 MIX08，7-7、8-8，模型种子 2026092702。末轮共 104,311 条受扰原观测。'
                  f'H {v["H"]:.3f}%，相对 R42、R13、R34 分别变化 {v["gain42"]:+.3f}、{v["gain13"]:+.3f}、{v["gain34"]:+.3f} 个百分点。'
                  f'旧类损失 {v["loss"]:.3f} 个百分点，原旧和历史新增最低保持 {min(v["old"]):.3f}%、{min(v["historical"]):.3f}%，最弱本批相对 R13 {min(v["batch"]):+.3f} 个百分点。'
                  f'独立 P0 {"通过" if v["P0"] else "未通过"}。',
                  f'波形消融中，加入新类的域信息使留出旧类和本批分别变化 {v["heldout"]:+.3f}、{v["heldout_batch"]:+.3f} 个百分点。']
    broad = root/'automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-relative-mix01-s2026092702-r39'
    if (broad/'results/verdict.json').exists():
        v = json.loads((broad/'results/verdict.json').read_text(encoding='utf-8'))['S0Q0']
        target = '../automation_reports/CV-SincNet/'+broad.name
        parts += ['', '### 全部开发外接收机的原观测复验',
                  f'[R39 结果与成本]({target}/report.md) · [逐单元对比]({target}/comparison.html)',
                  'R38 固定原版。P02 和 P03 的 MIX01，2-1、20-1、7-14、7-7、8-8，模型 2026092702。末轮 262,664 条。'
                  f'十单元等权 H {v["H"]:.3f}%，比原 R42、R13 与 R31 分别变化 {v["gain42"]:+.3f}、{v["gain13"]:+.3f}、{v["gain31"]:+.3f} 个百分点。'
                  f'旧类累计损失 {v["loss"]:.3f} 个百分点，旧类与历史新增最低保持 {min(v["old"]):.3f}%、{min(v["historical"]):.3f}%，最弱本批相对 R13 {min(v["batch"]):+.3f} 个百分点。'
                  f'独立 P0 {"通过" if v["P0"] else "未通过"}。',
                  f'互补留出度量中，联合估计使留出旧类和本批分别变化 {v["heldout"]:+.3f} 与 {v["heldout_batch"]:+.3f} 个百分点。']
    modulated = root/'automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-modulate-mix02-s2026092703-r41'
    if (modulated/'results/verdict.json').exists():
        v = json.loads((modulated/'results/verdict.json').read_text(encoding='utf-8'))['S0Q0']
        target = '../automation_reports/CV-SincNet/'+modulated.name
        parts += ['', '### 历史保护调制的十单元复验',
                  f'[R41 报告]({target}/report.md) · [分接收机比较]({target}/comparison.html)',
                  'R40 固定原版。P02 和 P03 的 MIX02，2-1、20-1、7-14、7-7、8-8，模型种子 2026092703。十单元末轮共 262,664 条。'
                  f'平均 H {v["H"]:.3f}%，比 R42、R13、R31 分别变化 {v["gain42"]:+.3f}、{v["gain13"]:+.3f}、{v["gain31"]:+.3f} 个百分点。'
                  f'旧类损失 {v["loss"]:.3f} 个百分点，最低保持为原旧 {min(v["old"]):.3f}%、历史新增 {min(v["historical"]):.3f}%。本批相对 R13 最差 {min(v["batch"]):+.3f} 个百分点。'
                  f'独立 P0 {"通过" if v["P0"] else "未通过"}。',
                  f'波形度量互补留出旧类和本批分别变化 {v["heldout"]:+.3f} 和 {v["heldout_batch"]:+.3f} 个百分点。']
    confirm = root/'automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-mix04-s2026092702-r26'
    if (confirm/'results/verdict.json').exists():
        v = json.loads((confirm/'results/verdict.json').read_text(encoding='utf-8'))['S1Q1']
        target = '../automation_reports/CV-SincNet/'+confirm.name
        parts += ['', '## 历史双侧恢复独立复验',
                  f'[R26 报告]({target}/report.md) · [独立单元对比]({target}/comparison.html)',
                  '双侧 DURA 路径按 R25 原假设冻结。P02、P03 各使用 MIX04 的 20-1 与 7-14，模型种子 2026092702，各自从 30 条旧类支持开始。四个单元的 26 类查询共 105,744 条。',
                  f'末轮 H {v["H"]:.3f}%，相对 R42 {v["gain42"]:+.3f} 个百分点，相对 R13 {v["gain13"]:+.3f} 个百分点。'
                  f'旧类损失 {v["loss"]:.3f} 个百分点。旧类、历史新类最低保持率 {min(v["old"]):.3f}%、{min(v["historical"]):.3f}%，最差本批较 R13 {min(v["batch"]):+.3f} 个百分点。'
                  f'本次独立复验{"通过" if v["P0"] else "未通过"} P0。'
                  f'独立六分支留出度量中，加入新类残差后，留出旧类和本批分别变化 {v["heldout"]:+.3f} 和 {v["heldout_batch"]:+.3f} 个百分点。']
    wave = root/'automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-wave-mix05-s2026092703-r29'
    if (wave/'results/verdict.json').exists():
        v = json.loads((wave/'results/verdict.json').read_text(encoding='utf-8'))['S1Q1']
        target = '../automation_reports/CV-SincNet/'+wave.name
        parts += ['', '### R28 波形核独立复验',
                  f'[R29 报告]({target}/report.md) · [逐单元对比]({target}/comparison.html)',
                  '双侧 DURA，P02 与 P03 的 MIX05，接收机 7-7、8-8，种子 2026092703。末轮 104,311 条。'
                  f'四单元等权 H {v["H"]:.3f}%，较原 R42、R13 和 R25 分别变化 {v["gain42"]:+.3f}、{v["gain13"]:+.3f}、{v["gain25"]:+.3f} 个百分点。'
                  f'旧类损失 {v["loss"]:.3f} 个百分点。旧类与历史新增最低保持为 {min(v["old"]):.3f}% 和 {min(v["historical"]):.3f}%，最差本批相对 R13 {min(v["batch"]):+.3f} 个百分点。'
                  f'按预登记{"通过" if v["P0"] else "未通过"}独立 P0。',
                  f'只看波形度量的两折留出消融，联合估计较仅旧类估计的旧类与本批变化为 {v["heldout"]:+.3f}、{v["heldout_batch"]:+.3f} 个百分点。']
    parts += ['', '## 跨身份域信息验证',
              '以下为分类预算相同的专用消融。两折互补留出旧类，仅在评分时分别检查未参与度量估计的身份。增益均为联合估计减去仅旧类估计的百分点差。R22 至 R25 及 R27 引用 R20 的度量对照。R28 只在两个波形投影核上估计共享度量，R30、R31、R34、R36、R38、R40 使用其原观测对照。R43 起的谱核消融仅有原观测结果，R46 复用 R43 的原始留出实验。R48、R50 和 R52 分别使用原子带、高阶子带、子带与延迟相位联合核。', '',
              '|估计方法|原观测留出旧类|原观测本批|DURA 留出旧类|DURA 本批|',
              '|---|---:|---:|---:|---:|']
    for tag,arm,label,item in data:
        if tag not in ('R18','R19','R20','R28','R43','R48','R50','R52','R54','R57','R60','R64','R68','R70','R72','R74','R76','R78','R80','R82','R84','R86','R88'):
            continue
        rid,_,v = item
        values = [v.get(path,{}).get(k) for path in ('S0Q0','S1Q1') for k in ('heldout','heldout_batch')]
        parts.append(f'|[{tag}](../automation_reports/CV-SincNet/{rid}/results/heldout.csv)|'
                     +'|'.join('—' if x is None else f'{x:+.3f}' for x in values)+'|')
    for tag,arm,label,item in data:
        if tag!='R21':
            continue
        rid,_,v = item
        parts += ['', '## C0 冷启动',
                  f'[独立报告](../automation_reports/CV-SincNet/{rid}/report.md) · '
                  f'[交互比较](../automation_reports/CV-SincNet/{rid}/comparison.html)',
                  f'旧类目标支持始终为零，原 30 条保留记录也从查询排除。新类支持依次累计 25、50、100 条。'
                  f'原观测与 DURA 的主版末轮 H 分别为 {v["S0Q0"]["H"]:.3f}% 和 {v["S1Q1"]["H"]:.3f}%。'
                  '该冷启动方案独立计分。']
    parts += ['', '## 支持集机制诊断',
              '[逐接收机五折统计](SCALR_SUPPORT_TRAJECTORIES_20261226.csv)只读取 R20 合法支持状态。每类留一条，剩余四条重建当轮和此前的判别器。末轮进一步在四条内重算删样一致性。数据中 missed_history 和 missed_arrivals 只统计本组首选正确却被另一组拦下的记录。',
              '复算命令为 `python -m tools.scalr_trajectory_diagnostics <R20本地支持目录> <新输出CSV>`。本地目录以 S0Q0 或 S1Q1、接收机、local-20.npz 组织。',
              '[波形支持诊断](SCALR_WAVE_SUPPORT_20261226.csv)使用同一物理记录的 R20 特征和 R28 波形投影状态。按每类留一比较六分支、复数投影、频谱及组合。复算命令为 `python -m tools.scalr_wave_support <local_artifacts目录> <新输出CSV>`。',
              '[首次到达的 24 个支持任务](SCALR_ORDER_SUPPORT_20261226.csv)在 P01、S0Q0 已注册 20 个新增类的支持内，按自然分组、交错与固定置换分别取 4 个互斥的五类子集。同一原观测在多个任务重用，结果只作开发诊断。复算命令为 `python -m tools.scalr_order_diagnostics <local_artifacts目录> <新输出CSV>`。',
              '[双谱核次序回放](SCALR_ORDER_SPECTRAL_20261226.csv)由上述命令的新版生成，新增五种读出。24 个任务中，R40 和 R43 的本批正确数为 383/600、400/600，原正确的 576 个决策分别转错 16、22 次。每个任务只用原观测支持，四条拟合与一条留出。',
              '[一致性保护的支持回放](SCALR_ORDER_GUARD_20261226.csv)使用同一 24 组任务。R46 原正确转错 10 次，本批正确 379/600，R13 为 355/600。相比 R43 提高稳定性的同时降低了新类接纳。',
              '', '## 数学依据与方法边界',
              '[WiSig](https://arxiv.org/abs/2112.15363)指出接收机和采集日期会影响识别。这里按物理池、接收机和场景单列各单元。多个信道抽样可能使用相同原始记录，统计保持配对。',
              '[R2-D2](https://arxiv.org/abs/1805.08136)在少样本任务中用解析岭分类器并通过求解器反传。[RanPAC](https://arxiv.org/abs/2307.02251)研究冻结模型、随机投影和去相关原型。本线保留冻结 PAMF，用真实注册支持构造相位与幅度投影核，未采用随机扩维或端到端元训练。',
              '[ACIL](https://arxiv.org/abs/2205.14922)分析固定特征下与联合求解一致的递推条件。本线 [R18 原观测](../automation_reports/CV-SincNet/20261226-phase2-scalr-shared-mix03-s2026092701-r18/results/costs.csv)的固定坐标分块求解与联合重算最大误差为 4.22×10⁻¹⁵。R43 重新估计残差度量和历史决策，实测次序影响另列。',
              '若目标特征写成身份均值加共享偏移和类内扰动，只有新增身份时，可将任意向量加到每个身份均值并从共享偏移扣除，观测不变。类内中心化能消去身份均值与平移，因此本线优先估计类内扰动，而不从无锚定的新设备单独推断绝对平移。',
              '设每类物理支持数为 K，群体身份数为 C。在每个身份均值未知时，类内残差的合计自由度为 C(K−1)。K=1 时该量为零。固定坐标下的联合核求解与分块更新可做数值比较。若重估残差白化，则所有已注册身份必须进入新坐标重算。递推保留历史判别会引入次序效应，需与等支持的次序对照分开评估。',
              '', '## 交付记录',
              'R18 至 R89 共登记 68 次运行，R77、R79、R85 未启动，R42 为既有正式基线编号。67 次已完成独立评分。[R32](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-prefix-mix06-s2026092704-r32/report.md) 因第四种子单样本元数据检查误用于多样本，在读取查询前停止。[R33](../automation_reports/CV-SincNet/20261226-phase2-scalr-confirm-prefix-mix06-s2026092704-r33/report.md) 修复检查后按原矩阵完成。',
              'R41、R43、R44、R46 的报告正文曾把场景 0 至 3 与相同编号的日期合并，已从原始 slices.csv 按 axis=scene 重新汇总。原预测、逐单元汇总、P0 判据和身份留出表均保持。',
              '', '## 评测范围',
              'P0 要求末轮 H 比 R42 至少高 1 个百分点且高于 R13，每次本批相对 R13 至多低 0.5 个百分点。旧类损失至多 8 个百分点，旧类、历史新增的每次相邻正确保持率分别至少 95%、90%。当前暂停双侧恢复目标，只评测原观测。开发和独立复验分表列出，完整基准另计。各行在独立评分前冻结，评测数据与支持拟合分离。']
    parts += ['', '[统一注册和推理入口](SCALR_REGISTRATION_20261226.md)']
    text = []
    for line in parts:
        if text and line and text[-1] and not (line.startswith('|') and text[-1].startswith('|')):
            text.append('')
        text.append(line)
    (root/'docs/SCALR_PROGRESS_20261226.md').write_text('\n'.join(text)+'\n',encoding='utf-8')


if __name__=='__main__':
    render(Path(__file__).resolve().parents[1])
