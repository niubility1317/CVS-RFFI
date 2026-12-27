"""Compare OSR research versions without choosing an operating point from query scores."""
import csv
import json
from pathlib import Path

RUNS = ['20261226-phase2-osr-continual-wisig-s2026092701-r%02d'%i for i in range(2,70)]
BASE = Path('automation_reports/CV-SincNet')
METHODS = ['核条件解释量','整设备留出','条件扩张','跨日配对学习','独立表征','R20 开集联测','独立负例','匿名方差方向','等规模留设备','前导码跨段验证','频偏漂移与碰撞','局部极值与秩','去频偏与响应','频偏困难负例','同包双路融合','双路质量加权','共同误收负例','准入事件重放','双向邻域校正','独立拒识与 R17B','短训练字段带边四频点','首次准入与正例保护','旧身份复核与撤销','新设备身份交接','短训练字段分段残差','交错周期自监督','跨日身份对比','注册分数校准','双训练字段响应','虚拟注册顺序轮换','移除赢家的配对差','模板端点复核','源端跨日精度矩阵','参考设备响应','响应水平与形状','成对排序','双边滤波','支持集系数迁移','成组竞争','条件残差','全响应匹配','跨周期相位斜率','重复测量修正','镜像三阶差分','周期相干度','参考特征可靠度','地面均值与星上中心库','注册类内协方差','跨版本新增准入','跨日方向软校正','登记中心差保护','频率与神经证据确认','八相位响应耦合','模板竞争份额','局部易混区域','旧模板恢复和复核','按恢复条件校准','时域和功放通道相关性','持续放行复核','整库非负重构','逐设备条件证据','交叉证据强度','跨设备证据强度','模板响应一致性','模板偏好校正','登记位移估计','单条支持影响','模板配对效应']


def build():
    rows, links = [], []
    for rid,name in zip(RUNS,METHODS,strict=True):
        folder = BASE/rid
        status = json.loads((folder/'results/status.json').read_text('utf8'))
        assert status['complete'] and status['queries']==1728 and status['builder']['receiver']=='1-20'
        links.append(dict(ver=rid[-3:],title=name,folder='../'+str(folder),primary=status['primary']))
        with (folder/'results/metrics.csv').open(encoding='utf-8-sig') as f:
            for a in csv.DictReader(f):
                rows.append(dict(ver=rid[-3:],path=a['path'],n=int(a['n']),arm=a['arm'],primary=a['arm']==status['primary'],
                    head='R17B' if 'osr' in status['costs'] else 'R20' if rid.endswith('r07') else 'R42',
                    subset=a['subset'],**{k:float(a[k]) if a[k] else None for k in
                        ['B','C','A','W','loss','R','H','auc','oscr','fixed_delta','near_reject','joint','upper_R']}))
    assert len({(r['ver'],r['arm'],r['path'],r['subset'],r['n']) for r in rows})==len(rows)
    all_rows = [r for r in rows if r['subset']=='all']
    assert len(all_rows)==len(RUNS)*64
    for path in ('raw','dura'):
        for n in (6,11,16,26):
            group = [r for r in all_rows if r['path']==path and r['n']==n]
            assert len(group)==len(RUNS)*8
            assert all(len({r['B'] for r in group if r['head']==head})==1 for head in ('R17B','R20','R42'))
            assert all(r['auc']+1e-9>=r['C']*r['R'] for r in group)
    with (BASE/RUNS[10]/'results/collision.csv').open(encoding='utf-8-sig') as f:
        collisions = [r for r in csv.DictReader(f) if r['role'] in ('known','permanent')]
    with (BASE/RUNS[12]/'results/rivals.csv').open(encoding='utf-8-sig') as f:
        rivals = list(csv.DictReader(f))
    with (BASE/RUNS[13]/'results/rivals.csv').open(encoding='utf-8-sig') as f:
        mined = list(csv.DictReader(f))
    with (BASE/RUNS[14]/'results/overlap.csv').open(encoding='utf-8-sig') as f:
        overlap = [r for r in csv.DictReader(f) if r['role']=='permanent']
    with (BASE/RUNS[15]/'results/quality.csv').open(encoding='utf-8-sig') as f:
        quality = list(csv.DictReader(f))
    with (BASE/RUNS[16]/'results/shared.csv').open(encoding='utf-8-sig') as f:
        shared = list(csv.DictReader(f))
    dest = Path('docs/OSR_DEVELOPMENT_20261226.html')
    with (BASE/RUNS[17]/'results/openings.csv').open(encoding='utf-8-sig') as f:
        openings = [r for r in csv.DictReader(f) if r['role']=='permanent' and r['path']=='dura' and r['arm'] in ('event_odds','joint_update')]
    assert len(openings)==60 and all(int(r['before'])-int(r['closed'])==int(r['kept'])==int(r['after'])-int(r['opened']) for r in openings)
    with (BASE/RUNS[18]/'results/persistent.csv').open(encoding='utf-8-sig') as f:
        persistence = [r for r in csv.DictReader(f) if r['group']=='fixed']
    assert all(sum(int(r['count']) for r in persistence if int(r['n'])==n)==480 for n in [6,11,16,26])
    with (BASE/RUNS[19]/'results/independence.csv').open(encoding='utf-8-sig') as f:
        independent = [[int(r[k]) for k in ('n','changed_nominations','changed_and_accepted','score_mismatches')] for r in csv.DictReader(f)]
    with (BASE/RUNS[20]/'results/retention.csv').open(encoding='utf-8-sig') as f:
        spectral = [r for r in csv.DictReader(f) if r['role']=='permanent']
    assert all(sum(int(r['count']) for r in spectral if int(r['n'])==n)==480 for n in [6,11,16,26])
    with (BASE/RUNS[21]/'results/entry.csv').open(encoding='utf-8-sig') as f:
        entry = [r for r in csv.DictReader(f) if r['hit']=='True']
    assert all(int(r['extra_reject'])==sum(int(r[k]) for k in ('entry_global','entry_old','entry_budget','later_lost')) for r in entry)
    with (BASE/RUNS[21]/'results/persistence.csv').open(encoding='utf-8-sig') as f:
        passed = [r for r in csv.DictReader(f) if r['role'] in ('future','permanent')]
    with (BASE/RUNS[22]/'results/revocations.csv').open(encoding='utf-8-sig') as f:
        renew = list(csv.DictReader(f))
    assert all(int(r['control'])==int(r['direct'])+int(r['inherited'])+int(r['retained']) for r in renew)
    with (BASE/RUNS[23]/'results/handover.csv').open(encoding='utf-8-sig') as f:
        transfers = list(csv.DictReader(f))
    assert len(transfers)==216 and all(int(r['already_live'])+int(r['reactivated'])==int(r['extra']) for r in transfers)
    with (BASE/RUNS[24]/'results/retention.csv').open(encoding='utf-8-sig') as f:
        positions = [r for r in csv.DictReader(f) if r['role']=='permanent']
    assert all(sum(int(r['count']) for r in positions if int(r['n'])==n)==480 for n in [6,11,16,26])
    with (BASE/RUNS[25]/'results/common.csv').open(encoding='utf-8-sig') as f:
        common = [r for r in csv.DictReader(f) if r['role']=='permanent']
    assert len(common)==160
    with (BASE/RUNS[26]/'results/common.csv').open(encoding='utf-8-sig') as f:
        calendar = [r for r in csv.DictReader(f) if r['role']=='permanent']
    with (BASE/RUNS[26]/'results/similarity.csv').open(encoding='utf-8-sig') as f:
        byday = [r for r in csv.DictReader(f) if r['unit']=='all' and r['view']=='mean']
    assert len(calendar)==160 and len(byday)==8
    with (BASE/RUNS[27]/'results/calibration.csv').open(encoding='utf-8-sig') as f:
        correction = list(csv.DictReader(f))
    assert len(correction)==16
    with (BASE/RUNS[28]/'results/fixed_auc.csv').open(encoding='utf-8-sig') as f:
        fixed_auc = list(csv.DictReader(f))
    assert len(fixed_auc)==128
    with (BASE/RUNS[29]/'results/position.csv').open(encoding='utf-8-sig') as f:
        order_rows = list(csv.DictReader(f))
    assert len(order_rows)==676
    with (BASE/RUNS[30]/'results/origin.csv').open(encoding='utf-8-sig') as f:
        origin = list(csv.DictReader(f))
    with (BASE/RUNS[30]/'results/budget.csv').open(encoding='utf-8-sig') as f:
        limits = list(csv.DictReader(f))
    assert len(limits)==9 and len(origin)==417
    with (BASE/RUNS[31]/'results/endpoint_trace.csv').open(encoding='utf-8-sig') as f:
        recheck = list(csv.DictReader(f))
    assert len(recheck)==708
    with (BASE/RUNS[32]/'results/fixed_auc.csv').open(encoding='utf-8-sig') as f:
        precision_auc = list(csv.DictReader(f))
    with (BASE/RUNS[32]/'results/held.csv').open(encoding='utf-8-sig') as f:
        metric_held = list(csv.DictReader(f))
    assert len(precision_auc)==128 and len(metric_held)==8
    with (BASE/RUNS[32]/'results/dominance.csv').open(encoding='utf-8-sig') as f:
        conflict = list(csv.DictReader(f))
    assert len(conflict)==32
    with (BASE/RUNS[33]/'results/conflicts.csv').open(encoding='utf-8-sig') as f:
        changed_edges = list(csv.DictReader(f))
    with (BASE/RUNS[33]/'results/registration_gain.csv').open(encoding='utf-8-sig') as f:
        gains = list(csv.DictReader(f))
    assert len(changed_edges)==104 and len(gains)==24
    def results(i, name):
        with (BASE/RUNS[i-2]/'results'/name).open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))

    tighter = results(35, 'dual.csv')
    for run in range(36, len(RUNS)+2):
        tighter.extend(r for r in results(run, 'dual.csv') if int(r['columns'])==8*(run-20))
    assert len(tighter)==8*(len(RUNS)-32)
    profile_gain, rank_gain, cross_gain, support_gain = [results(i, 'registration_gain.csv') for i in range(36, 40)]
    assert all(len(a)==24 for a in [profile_gain, rank_gain, cross_gain, support_gain])
    field_pairs = results(38, 'support_pairs.csv')
    conditional_gain = results(41, 'registration_gain.csv')
    audits = results(41, 'conditional_audit.csv')
    joint_scene = results(41, 'scene_bound.csv')
    assert len(audits)==8 and len(joint_scene)==12 and len(conditional_gain)==24
    transfer_gain64 = results(64, 'registration_gain.csv')
    transfer_bound64 = results(64, 'integer_scenes.csv')
    transfer_stats64 = results(64, 'transfer.csv')
    transfer_attr64 = results(64, 'attribution.csv') + results(64, 'prior_attribution.csv')
    assert len(transfer_attr64)==480
    assert len(transfer_gain64)==24 and len(transfer_bound64)==12 and len(transfer_stats64)==96
    duo_gain69 = results(69,'registration_gain.csv')
    duo_bound69 = results(69,'integer_scenes.csv')
    duo_mass69 = results(69,'pair_mass.csv')
    duo_match69 = results(69,'pair_match.csv')
    duo_flips69 = results(69,'pair_flips.csv')
    duo_role69 = results(69,'pair_role.csv')
    assert len(duo_role69)==708
    duo_mask69 = results(69,'pair_by_omission.csv')
    assert [len(z) for z in (duo_gain69,duo_bound69,duo_mass69,duo_match69,duo_flips69,duo_mask69)]==[24,12,72,576,72,177]
    shot_gain68 = results(68, 'registration_gain.csv')
    shot_bound68 = results(68, 'integer_scenes.csv')
    shot_effect68 = results(68, 'influence.csv')
    shot_changes68 = results(68, 'influence_flips.csv')
    shot_rank68 = results(68, 'rank_obligations.csv')
    shot_pairs68 = results(68, 'paired_devices.csv')
    shot_match68 = results(68, 'influence_matched.csv')
    assert len(shot_match68)==192
    same68 = results(68,'influence_template.csv')
    assert len(same68)==192
    shot_match68.extend(same68)
    assert [len(z) for z in (shot_gain68,shot_bound68,shot_effect68,shot_changes68,shot_rank68,shot_pairs68)]==[24,12,72,72,384,96]
    off_gain67 = results(67, 'registration_gain.csv')
    off_bound67 = results(67, 'integer_scenes.csv')
    off_stats67 = results(67, 'offset.csv')
    off_detail67 = results(67, 'offset_details.csv')
    off_rank67 = results(67, 'rank_obligations.csv')
    off_pairs67 = results(67, 'paired_devices.csv')
    assert [len(z) for z in (off_gain67,off_bound67,off_stats67,off_detail67,off_rank67,off_pairs67)]==[24,12,144,96,384,96]
    pref_gain66 = results(66, 'registration_gain.csv')
    pref_bound66 = results(66, 'integer_scenes.csv')
    pref_stats66 = results(66, 'preference.csv')
    pref_check66 = results(66, 'preference_shift.csv')
    pref_score66 = results(66, 'penalty.csv')
    pref_pairs66 = results(66, 'paired_devices.csv')
    assert [len(z) for z in (pref_gain66,pref_bound66,pref_stats66,pref_check66,pref_score66,pref_pairs66)]==[24,12,192,132,216,96]
    cohort_gain65 = results(65, 'registration_gain.csv')
    cohort_bound65 = results(65, 'integer_scenes.csv')
    cohort_stats65 = results(65, 'cohort.csv')
    cohort_parts65 = results(65, 'pa_parts.csv')
    cohort_single65 = results(65, 'pa_single.csv')
    paired65 = results(65, 'paired_devices.csv')
    assert len(cohort_single65)==72 and len(paired65)==64
    assert len(cohort_gain65)==24 and len(cohort_bound65)==12 and len(cohort_stats65)==120 and len(cohort_parts65)==432
    modules64 = results(64, 'module_days.csv')
    assert len(modules64)==120
    crossed_gain = results(63, 'registration_gain.csv')
    crossed_bound = results(63, 'integer_scenes.csv')
    crossed_stats = results(63, 'factorial.csv')
    crossed_eff = results(63, 'effects.csv')
    assert len(crossed_gain)==24 and len(crossed_bound)==12 and len(crossed_stats)==192 and len(crossed_eff)==168
    mix_gain = results(62, 'registration_gain.csv')
    mix_archive = results(62, 'r17_archive.csv')
    mix_jack = results(62, 'h_deletion.csv')
    assert len(mix_archive)==672 and len(mix_jack)==10
    mix_bound = results(62, 'integer_scenes.csv')
    mix_stats = results(62, 'mixture.csv')
    assert len(mix_gain)==24 and len(mix_bound)==12 and len(mix_stats)==96
    projection_gain = results(61, 'registration_gain.csv')
    projection_bound = results(61, 'integer_scenes.csv')
    projection_stats = results(61, 'projection.csv')
    projection_drop = results(61, 'contribution.csv')
    assert len(projection_drop)==48
    assert len(projection_gain)==24 and len(projection_bound)==12 and len(projection_stats)==96
    interval_gain = results(60, 'registration_gain.csv')
    interval_bound = results(60, 'integer_scenes.csv')
    interval_stats = results(60, 'intervals.csv')
    interval_rank = results(60, 'active_ranks.csv')
    assert len(interval_gain)==24 and len(interval_bound)==12 and len(interval_stats)==672 and len(interval_rank)==96
    gram_gain = results(59, 'registration_gain.csv')
    gram_bound = results(59, 'integer_scenes.csv')
    gram_witness = results(59, 'witness.csv')
    assert len(gram_gain)==24 and len(gram_bound)==12 and len(gram_witness)==72
    wait_gain = results(58, 'registration_gain.csv')
    wait_bound = results(58, 'integer_scenes.csv')
    wait_effect = results(58, 'effects.csv')
    assert len(wait_gain)==24 and len(wait_bound)==12 and len(wait_effect)==168
    renew_gain = results(57, 'registration_gain.csv')
    renew_bound = results(57, 'integer_scenes.csv')
    renew_effect = results(57, 'effects.csv')
    renew_limit = results(57, 'limit_native.csv')
    assert len(renew_gain)==24 and len(renew_bound)==12 and len(renew_effect)==168 and len(renew_limit)==8
    local_gain = results(56, 'registration_gain.csv')
    local_bound = results(56, 'integer_scenes.csv')
    local_profile = results(56, 'profile.csv')
    local_modules = results(56, 'overlap.csv')
    local_split = results(56, 'bottlenecks.csv')
    local_causes = results(56, 'causes.csv')
    assert len(local_causes)==112
    assert len(local_gain)==24 and len(local_bound)==12 and len(local_profile)==12 and len(local_modules)==len(local_split)==40
    exposure_gain = results(55, 'registration_gain.csv')
    exposure_bound = results(55, 'integer_scenes.csv')
    exposure_risk = results(55, 'risk_transfer.csv')
    exposure_repeat = results(55, 'recurrence.csv')
    assert len(exposure_gain)==24 and len(exposure_bound)==12 and len(exposure_risk)==8 and len(exposure_repeat)==48
    harmonic_gain = results(54, 'registration_gain.csv')
    harmonic_bound = results(54, 'integer_scenes.csv')
    harmonic_rows = results(54, 'harmonic_rank.csv')
    assert len(harmonic_gain)==24 and len(harmonic_bound)==12 and len(harmonic_rows)==118
    family_gain = results(53, 'registration_gain.csv')
    family_bound = results(53, 'integer_scenes.csv')
    family_rows = results(53, 'family_confirmation.csv')
    assert len(family_gain)==24 and len(family_bound)==12 and len(family_rows)==288
    guard_gain = results(52, 'registration_gain.csv')
    guard_bound = results(52, 'integer_scenes.csv')
    guard_energy = results(52, 'guard_energy.csv')
    claim_pairs = [r for r in results(52, 'claim_separation.csv') if r['arm']=='protected_event']
    assert len(guard_gain)==24 and len(guard_bound)==12 and len(guard_energy)==64 and len(claim_pairs)==590
    day_gain = results(51, 'registration_gain.csv')
    day_bound = results(51, 'integer_scenes.csv')
    errors51 = results(51, 'bottlenecks.csv')
    geometry51 = results(51, 'feature_attribution.csv')
    day_variance = results(51, 'day_variance.csv')
    assert len(day_gain)==24 and len(day_bound)==12 and len(errors51)==len(geometry51)==40 and len(day_variance)==64
    for r in errors51:
        assert int(r['count'])==sum(int(r[k]) for k in ('hit','route_only','rank_error'))
    entry_gain = results(50, 'registration_gain.csv')
    entry_bound = results(50, 'integer_scenes.csv')
    event_diff = results(50, 'entry_events.csv')
    origin_pairs = results(50, 'entry_origins.csv')
    assert len(entry_gain)==24 and len(entry_bound)==12 and len(event_diff)==48
    assert sum(int(r['count']) for r in origin_pairs)==16
    wccn_gain = results(49, 'registration_gain.csv')
    wccn_bound = results(49, 'integer_scenes.csv')
    wccn_support = results(49, 'support_wccn.csv')
    wccn_open = [r for r in results(49, 'openings.csv') if r['arm']=='rolling_event' and r['path']=='dura']
    assert len(wccn_gain)==24 and len(wccn_bound)==12 and len(wccn_support)==48 and len(wccn_open)==108
    for r in wccn_open:
        assert int(r['opened_via_refit'])+int(r['opened_via_admission'])==int(r['opened'])
        assert int(r['closed_after_refit'])+int(r['closed_at_final_cut'])==int(r['closed'])
    compact_gain = results(48, 'registration_gain.csv')
    compact_bound = results(48, 'integer_scenes.csv')
    compact_size = results(48, 'memory.csv')
    assert len(compact_gain)==24 and len(compact_bound)==12 and len(compact_size)==8
    axis_gain = results(47, 'registration_gain.csv')
    axis_bound = results(47, 'scene_bound.csv')
    axis_pairs = results(47, 'axis_pairs.csv')
    assert len(axis_gain)==24 and len(axis_bound)==12 and len(axis_pairs)==44
    cycle_gain = results(46, 'registration_gain.csv')
    cycle_bound = results(46, 'scene_bound.csv')
    cycle_pairs = results(46, 'cycle_pairs.csv')
    assert len(cycle_gain)==24 and len(cycle_bound)==12 and len(cycle_pairs)==88
    mirror_gain = results(45, 'registration_gain.csv')
    mirror_bound = results(45, 'scene_bound.csv')
    mirror_pairs = results(45, 'mirror_pairs.csv')
    assert len(mirror_gain)==24 and len(mirror_bound)==12 and len(mirror_pairs)==44
    replica_gain = results(44, 'registration_gain.csv')
    replica_bound = results(44, 'scene_bound.csv')
    replica_stats = results(44, 'support_replicate.csv')
    replica_offset = results(44, 'support_offset.csv')
    replica_matched = results(44, 'support_matched.csv')
    assert len(replica_offset)==len(replica_matched)==24
    replica_delta = results(44, 'deletion.csv')
    assert len(replica_gain)==24 and len(replica_bound)==12
    assert len(replica_stats)==48 and len(replica_delta)==140
    slope_gain = results(43, 'registration_gain.csv')
    slope_bound = results(43, 'scene_bound.csv')
    sensitivity = results(43, 'slope_precision.csv')
    deletion = results(43, 'deletion.csv')
    slope_stats = results(43, 'support_slope.csv')
    assert len(slope_gain)==24 and len(slope_bound)==12 and len(sensitivity)==8
    assert len(deletion)==140 and len(slope_stats)==48
    pattern_gain = results(42, 'registration_gain.csv')
    patterns = results(42, 'conditional_audit.csv')
    next_scene = results(42, 'scene_bound.csv')
    assert len(patterns)==8 and len(next_scene)==12 and len(pattern_gain)==24
    dependence = results(40, 'dependence.csv')
    assert len(dependence)==32
    group_gallery = results(40, 'gallery_auc.csv')
    compete_gain = results(40, 'registration_gain.csv')
    assert len(group_gallery)==96 and len(compete_gain)==24
    gallery = results(39, 'gallery_auc.csv')
    assert len(gallery)==96
    field_check = results(39, 'support_permutation.csv')
    assert len(field_pairs)==8 and len(field_check)==16
    dest.write_text(HTML.replace('DATA_JSON',json.dumps(dict(rows=rows,links=links,collisions=collisions,rivals=rivals,mined=mined,overlap=overlap,quality=quality,shared=shared,openings=openings,persistence=persistence,independent=independent,spectral=spectral,entry=entry,passed=passed,renew=renew,transfers=transfers,positions=positions,common=common,calendar=calendar,byday=byday,correction=correction,fixed_auc=fixed_auc,order_rows=order_rows,origin=origin,limits=limits,recheck=recheck,precision_auc=precision_auc,metric_held=metric_held,conflict=conflict,changed_edges=changed_edges,gains=gains,tighter=tighter,profile_gain=profile_gain,rank_gain=rank_gain,cross_gain=cross_gain,field_pairs=field_pairs,support_gain=support_gain,field_check=field_check,gallery=gallery,group_gallery=group_gallery,compete_gain=compete_gain,dependence=dependence,conditional_gain=conditional_gain,audits=audits,joint_scene=joint_scene,pattern_gain=pattern_gain,patterns=patterns,next_scene=next_scene,slope_gain=slope_gain,slope_bound=slope_bound,sensitivity=sensitivity,deletion=deletion,slope_stats=slope_stats,replica_gain=replica_gain,replica_bound=replica_bound,replica_stats=replica_stats,replica_delta=replica_delta,replica_offset=replica_offset,replica_matched=replica_matched,mirror_gain=mirror_gain,mirror_bound=mirror_bound,mirror_pairs=mirror_pairs,cycle_gain=cycle_gain,cycle_bound=cycle_bound,cycle_pairs=cycle_pairs,axis_gain=axis_gain,axis_bound=axis_bound,axis_pairs=axis_pairs,compact_gain=compact_gain,compact_bound=compact_bound,compact_size=compact_size,wccn_gain=wccn_gain,wccn_bound=wccn_bound,wccn_support=wccn_support,wccn_open=wccn_open,entry_gain=entry_gain,entry_bound=entry_bound,event_diff=event_diff,origin_pairs=origin_pairs,day_gain=day_gain,day_bound=day_bound,errors51=errors51,geometry51=geometry51,day_variance=day_variance,guard_gain=guard_gain,guard_bound=guard_bound,guard_energy=guard_energy,claim_pairs=claim_pairs,family_gain=family_gain,family_bound=family_bound,family_rows=family_rows,harmonic_gain=harmonic_gain,harmonic_bound=harmonic_bound,harmonic_rows=harmonic_rows,exposure_gain=exposure_gain,exposure_bound=exposure_bound,exposure_risk=exposure_risk,exposure_repeat=exposure_repeat,local_gain=local_gain,local_bound=local_bound,local_profile=local_profile,local_modules=local_modules,local_split=local_split,local_causes=local_causes,renew_gain=renew_gain,renew_bound=renew_bound,renew_effect=renew_effect,renew_limit=renew_limit,wait_gain=wait_gain,wait_bound=wait_bound,wait_effect=wait_effect,gram_gain=gram_gain,gram_bound=gram_bound,gram_witness=gram_witness,interval_gain=interval_gain,interval_bound=interval_bound,interval_stats=interval_stats,interval_rank=interval_rank,projection_gain=projection_gain,projection_bound=projection_bound,projection_stats=projection_stats,projection_drop=projection_drop,mix_gain=mix_gain,mix_bound=mix_bound,mix_stats=mix_stats,mix_archive=mix_archive,mix_jack=mix_jack,crossed_gain=crossed_gain,crossed_bound=crossed_bound,crossed_stats=crossed_stats,crossed_eff=crossed_eff,transfer_gain64=transfer_gain64,transfer_bound64=transfer_bound64,transfer_stats64=transfer_stats64,transfer_attr64=transfer_attr64,modules64=modules64,cohort_gain65=cohort_gain65,cohort_bound65=cohort_bound65,cohort_stats65=cohort_stats65,cohort_parts65=cohort_parts65,cohort_single65=cohort_single65,paired65=paired65,pref_gain66=pref_gain66,pref_bound66=pref_bound66,pref_stats66=pref_stats66,pref_check66=pref_check66,pref_score66=pref_score66,pref_pairs66=pref_pairs66,off_gain67=off_gain67,off_bound67=off_bound67,off_stats67=off_stats67,off_detail67=off_detail67,off_rank67=off_rank67,off_pairs67=off_pairs67,shot_gain68=shot_gain68,shot_bound68=shot_bound68,shot_effect68=shot_effect68,shot_changes68=shot_changes68,shot_rank68=shot_rank68,shot_pairs68=shot_pairs68,shot_match68=shot_match68,duo_gain69=duo_gain69,duo_bound69=duo_bound69,duo_mass69=duo_mass69,duo_match69=duo_match69,duo_flips69=duo_flips69,duo_mask69=duo_mask69,duo_role69=duo_role69),ensure_ascii=False,
                    separators=(',',':'),allow_nan=False).replace('<',r'\u003c')),encoding='utf8')


HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>WiSig 开放注册 · 六十八轮配对实验</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#152d3b;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1270px;margin:auto;padding:32px 24px}
h1{font-size:32px;margin:5px 0}h2{font-size:20px;margin:24px 0 8px}p{color:#455e6e;margin:6px 0 12px}
small{color:#587384;letter-spacing:.5px}select{padding:7px 10px;background:white;border:1px solid #b7c9d0;border-radius:5px}
nav{display:flex;flex-wrap:wrap;gap:16px;margin:17px 0}label{display:flex;gap:6px;align-items:center}
section{border-radius:9px;overflow:auto;border:1px solid #dde6eb;background:white}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px;white-space:nowrap}
td,th{padding:8px 11px;text-align:right;border-bottom:1px solid #e3eaef}td:first-child,th:first-child{text-align:left}
th{background:#e5ecf1;color:#325667}tr.focus{background:#e6f5f3}tr:hover{background:#edf3fb}
#result{background:#113449;color:white;padding:16px;border-radius:8px}#result b{color:#97eed2}
a{color:#075d85;text-decoration:none}a:hover{text-decoration:underline}.links{display:flex;gap:20px;flex-wrap:wrap}
.graph{display:flex;min-width:245px;align-items:center;gap:12px}.bar{width:170px;position:relative;height:10px;background:#e2e9ed}
.mark{height:10px;background:#137b75}.line{position:absolute;height:16px;width:2px;top:-3px;background:#d55a35}
</style><main><small>OSR　/　WiSig　/　RX 1-20　/　5-shot　/　2026-12-26</small>
<h1>注册库从 6 台扩到 26 台后，拒识有多难？</h1>
<p>68 轮共用 1,728 条查询和 10 台全程未知设备。R17B 为当前提名模块，3136 个工作点。历史 R42 和 R20 各 1152 和 64 个工作点，包含复用对照。按分类器分列闭集基准与拒识上限。r16 至 r20 每轮的两行共用同一套拒识分，输入选项仅切换 R42 的分类提名，未知接收判定和计算成本只计一次。</p>
<nav><label>分类器<select id="head"><option value="R17B">R17B · 当前联测</option><option value="R42">R42 · 历史</option><option value="R20">R20 · 历史</option></select></label><label>输入<select id="path"><option value="dura">双路 DURA</option><option value="raw">原始受扰</option></select></label>
<label>注册数量<select id="n"><option>26</option><option>16</option><option>11</option><option>6</option></select></label>
<label>范围<select id="subset"></select></label><label>明细<select id="scope"><option value="all">全部方法</option><option value="primary">仅预登记主版</option></select></label></nav>
<div id="result"></div>
<h2>每轮预登记主版</h2><p>数值以 % 计。正确损失为闭集正确率减正确接收率，固定误收变化与正确损失均为百分点。联合成功指同一记录从拒绝变为正确接收。</p>
<section id="top"></section>
<h2>在同一输入与切片下，分数的排序上限</h2>
<p>橙色竖线对应 81% 和 90%。左栏检查 AUROC 必要条件，右栏只在满足已知接收至少 90%、正确损失至多 2 个百分点的门限上求未知拒识率上限。两列分别取最大值，仅用于诊断。</p>
<section id="limits"></section>
<div id="cfo"><h2>同一批 480 条未知信号的频偏碰撞</h2><p>r12 · 仅 R42 全部日期与场景。若一个信号与至少两台设备的频偏之差都在各自的 2 个预测尺度内，记为多邻居。有效邻居数为归一化频偏权重平方和的倒数。选中的注册阶段以底色突出。</p><section id="frequency"></section>
<h2>真设备能否胜过频偏最接近的其他设备？</h2>
<p>r14 · 与上方同一路径和注册阶段，只看已知查询。先按频偏选出最相近的错误设备，再比较两个设备的验证分，同分计半。表内为各组按类宏平均胜率。最后一栏用全库验证分最大值核对身份，最终提名仍用 R42。</p>
<section id="rivals"></section>
<h2>频偏近邻负例的影响</h2>
<p>r15 · 同一批已知信号。并列频偏最近的错误设备按训练权重均分。后三行共用同一套双表征，最后两行固定同一组拟合参数，仅改变似然修正。</p>
<section id="mined"></section>
<h2>同一批未知记录，两路犯错有多少重叠？</h2><p>r16 · 全程未知 480 条。前两路各用自己的冻结单路边界。每组后四列表示在不同融合策略下仍被误收的条数，四组互斥。切换注册数量可查看同一批设备在各阶段的变化。</p>
<section id="overlap"></section>
<h2>共同误收集中在哪些未注册设备？</h2><p>r18 · 10 台全程未知设备，每台有 48 条跨日记录。两路均放行的列是 r16 两个单路验证器同时误收的记录数。后三列统计这些记录中仍通过新一轮动态边界的条数，点击上方注册数量比较增量。</p>
<section id="shared"></section>
<h2>净误收变化背后有多少新错误？</h2><p>r19 · 同一批 480 条全程未知查询，共用一套拒识决策。更新前减去纠回得到持续误收，再加上新增得到更新后的总数。净增用百分点，其余计数用条。高亮行对应所选注册阶段。</p>
<section id="openings"></section>
<h2>双侧校正能否拦住持续误收？</h2><p>r20 · 将每个阶段的 480 条固定未知按 r19 的决定拆开，再查看四种动态策略各接收多少条。高低组按获胜模板在其他设备支持上的相似度分成两半。切换注册数查看对应阶段。</p>
<section id="persistent"></section></div>
<div id="qualityBox"><h2>信号质量是否改变恢复信号的权重？</h2><p>r17 · 按所选日期或场景统计当前阶段的类别宏平均。权重先在一条记录的全体候选间平均。后两列是未知误收或已知接收，均用动态更新。固定权重和质量加权共用冻结的两路匹配器。</p><section id="quality"></section></div>
<h2>各方法的同一工作点</h2><p>蓝绿色底行为事先登记的主版。所有控制项均使用支持集或独立源端确定的工作点。分场景仅统计实际出现的设备。</p>
<section id="detail"></section><div id="headCheck"><h2>截至第 69 轮的经验教训</h2><p>以下小结固定为 26 类恢复路，后面的表格随筛选更新。第 65 轮末次扩库的误收总数未变，实际有 15 条新误收和 15 条新拦截。第 67 轮统一平移分数后没有改变已知与未知的排序。第 68 轮的删样校正只少误收 3 条，却多损失了 21 条正确接收。第 69 轮相同遮挡下，模拟未知比真正未注册设备容易区分，平均 AUROC 相差 15.15 个百分点。后续应区分模拟和真实拒识表现。<a href="OSR_FINDINGS_20261226.md">查看经验教训和后续验证方案</a></p><h2>隐藏一台设备能模拟从未注册的设备吗？</h2><p>第 69 轮只在评分后做遮挡。对所有记录隐去同一个模板，固定其余已知记录，用被遮挡设备或 10 台全程未知作负例。下表为纯配对增量的 AUROC，按遮挡位置等权平均。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r69/results/pair_by_omission.csv">按位置核查</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r69/results/pair_masked.csv">掩码对照</a></p><section id="mask69"></section><h2>从哪一步排除模拟未知设备？</h2><p>固定同样的可见候选，分别从登记配对表去掉探针行、重新投影、再同时去掉探针行和模板列。以下报告两日合并结果。均值差保留方向，绝对差先对每台取绝对值再平均。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r69/results/pair_role.csv">708 行逐设备归因</a></p><section id="role69"></section><h2>移除最高响应后，其他设备仍能通过全局匹配吗？</h2><p>只看第 65 轮已接受记录，按条数展示。去除操作只影响此处的全局池，原动态判定保持不动。有效候选数为各模板归一化权重平方和的倒数。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r69/results/pair_mass.csv">两日完整记录</a></p><section id="mass69"></section><h2>配对校正的收益与损伤</h2><p>已接收认对和错认分开与误收固定未知作比较，报告增量胜率。正式判定的变化以第 65 轮为对照。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r69/results/pair_match.csv">同模板分层</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r69/results/pair_flips.csv">改判与排序变化</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r69/results/pair_transfer.csv">登记留出与迁移</a></p><section id="share69"></section><section id="flips69"></section><h2>一条注册样本足以改变原来的判定吗？</h2><p>第 68 轮。固定第 65 轮已接收的记录，逐一删去内部首选设备的 5 条支持之一。每次只更新当前候选的匹配，保留其他模板、功放证据、前缀和阈值。下表按记录计数，首选变化和转拒都指五次中至少发生一次，两者可以重叠。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r68/results/influence.csv">逐日与分组</a></p><section id="revoke68"></section><h2>对不稳定候选扣分有帮助吗？</h2><p>按同包比较新增分数对已知和误收固定未知的增量 AUROC，再比较实际工作点。增减值均相对第 65 轮。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r68/results/influence_flips.csv">两日改判</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r68/results/paired_devices.csv">设备重采样</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r68/results/rank_obligations.csv">双 90% 排序下界</a></p><section id="score68"></section><h2>控制首选分数和分差后，结论如何？</h2><p>按已接收记录的首选分数与第一、第二名分差分别分四组。比较分数与分差同组、同首选设备和三项均匹配的记录。表中为诊断用的配对比较，未参与实际判定。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r68/results/influence_matched.csv">分数匹配</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r68/results/influence_template.csv">同模板匹配</a></p><section id="strata68"></section><section id="flips68"></section><section id="ranks68"></section><h2>从当前排序到双 90%，至少要改变多少关系？</h2><p>第 67 轮，同一前缀每台设备有相同记录数。每条已知如果要被接受，排在它之前或与它同分的未知记录就必须落在允许误收的总数以内。按这个条件计算接收上界和必须改变顺序的已知与未知配对数，同时保护正确提名。这里只在冻结评分后核算，未用这些结果设定阈值。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r67/results/rank_obligations.csv">双 90% 和双 95% 明细</a></p><section id="rank67"></section><h2>星上支持能否估出次选分数的位移？</h2><p>将登记计算的均值与单包解析值比较。正差表示登记时估高了。改判以第 65 轮为参照，重采样保持各注册组台数。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r67/results/offset_details.csv">分组误差</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r67/results/offset.csv">同包改判</a></p><section id="bias67"></section><section id="flips67"></section><section id="boot67"></section><h2>登记模板的偏好能否跨日复现？</h2><p>第 66 轮。对每台被排除的模板，用其余设备五折异机响应估计参考分布。下表比较参考分布和真实固定未知的偏好，TV 为平均总变差距离，按百分数显示。脱离均匀分布的方向用余弦表示。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r66/results/preference_shift.csv">未知分布与剔除设备</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r66/results/split_preferences.csv">登记样本互斥拆分</a></p><section id="reference66"></section><h2>为什么接回了更多已知和未知？</h2><p>保持第 59 轮已接受分组。增量 AUROC 衡量新增分数对认对组、错认组与固定未知的分离。主版采用偏好校正，决策改变均与第 65 轮比较。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r66/results/preference.csv">各日期与分量</a></p><section id="parts66"></section><section id="flips66"></section><p>第 66 轮相对第 65 轮的分数变化，逐条精确拆成三项。显示均值，空组留空。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r66/results/penalty.csv">原始分量</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r66/results/paired_devices.csv">按设备重采样</a></p><section id="penalty66"></section><section id="boot66"></section><h2>功放增量来自整体水平，还是与设备的对应关系？</h2><p>第 65 轮。固定第 59 轮已接收的记录，比较新增证据区分已知与误收固定未知的 AUROC。最后一行只看移除首选后的增量，未单独作出判定。下方实际改判以第 62 轮条件求和为对照。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r65/results/cohort.csv">日期和逐台剔除</a></p><section id="cohort65"></section><section id="flips65"></section><h2>换一批设备后，表现差异是否仍稳定？</h2><p>按原登记角色成对重采样 10,000 次，只改变评分设备的权重。下表为主版相对 r62 的差值，单位为百分点。比例列显示重采样时该指标更高的频率。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r65/results/paired_devices.csv">设备敏感性明细</a></p><section id="boot65"></section><h2>只置换功放响应时，哪一部分保留区分力？</h2><p>固定原分数中的条件校正，仅随机打乱功放响应与登记身份的对应关系，计算精确置换均值。按认对和错认两组显示功放增量的排序能力。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r65/results/pa_parts.csv">三项分解与日期</a></p><section id="parts65"></section><div id="donorBlock65"><h2>同场景下只换一条功放响应</h2><p>保持首个匹配向量不动，在独立评分端穷举同一场景的单包替换，按原记录等权比较。对照列先平均全部合格响应，参考条数随组别改变。仅 26 类。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r65/results/pa_single.csv">单包对照</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r65/results/pa_donors.csv">两日与场景</a></p><section id="donors65"></section></div><h2>哪些环节限制了正确接收？</h2><p>每台设备 48 条，同组按记录数计。前两列对照使用 PAMF 原生或 C8 映射后的八分支余弦排序。正式身份由 R17B 提名。仅分组错指给出真实新旧分组后可纠正的条数，组内错指分组正确仍会排错的条数。末三列使用第 64 轮主版。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r56/results/bottlenecks.csv">身份分解</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r64/results/devices.csv">本轮逐设备</a></p><section id="modules64"></section><h2>固定每条拒识决定后，更换身份排序能多接对多少？</h2><p>按相同登记组和日期比较三个排序。原生和映射采用五条支持形成的每分支中心，仅在评分侧计算。三者都错表示均未选中真实设备。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r64/results/module_days.csv">下载 120 行配对分解</a></p><section id="moduleDays64"></section><h2>功放之外的分支能否提供跨设备证据？</h2><p>第 64 轮。冻结五折登记配对表，按设备排除相关行列后估计分离强度。联合使用时域、功放和跨分支通道相关性。表中增量排序只比较第 59 轮功放基准已接收记录，改判对照采用第 62 轮条件求和。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r64/results/transfer.csv">完整分组与留出统计</a></p><section id="levels64"></section><section id="pairs64"></section><h2>去掉真实候选后还剩多少区分力？</h2><p>只在评分后，从新增证据的分子和分母同时移除真实候选。比较第 59 轮功放版已接收的已知与同批误收的固定未知。这里的 AUROC 只衡量分数增量，不重算正式判定。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r64/results/attribution.csv">第 64 轮分解</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r64/results/prior_attribution.csv">第 62 轮同组对照</a></p><section id="attr64"></section><h2>方向、证据强度与候选范围，哪一项影响更大？</h2><p>第 62、63 轮合并检验。方向与强度分别由原始功放相似度或其条件残差提供。强度用登记支持上的标准化同异机差值表示。选中类数与路径后，比较同一批查询的八种结果。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r63/results/factorial.csv">八个工作点</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r63/results/paired_axes.csv">逐对差异</a></p><section id="full63"></section><p>按另外两个因素的四种组合平均，变化以百分点计。方向和强度均从原值换到条件值，候选从首选改为求和。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r63/results/effects.csv">分日与交互差</a></p><section id="main63"></section><div id="full62"><h2>截至第 62 轮的 26 类历史对照</h2><p>R21 至 R62 共 336 列，含消融和重复对照。分别查看实际 H、AUROC 和满足已知双约束时拒识的经验上限。每行保留原工作点，最高值仅用于回顾。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r62/results/r17_archive.csv">全部配对结果</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r62/results/h_deletion.csv">逐一剔除设备</a></p><section id="history62"></section><section id="sensitivity62"></section></div><h2>保留候选身份后，哪些记录的增量更高？</h2><p>第 62 轮。在功放基准已接收的同一批记录上比较增量对固定未知的排序。首选只用排名第一的设备，求和保留全部候选。条件版估计原分数已解释的部分。第二张表对比同一基准的实际改判。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r62/results/mixture.csv">增量和权重诊断</a></p><section id="ranks62"></section><section id="flips62"></section><h2>已知设备被认错时，整库证据还有区分力吗？</h2><p>第 61 轮。只看第 59 轮功放版已接收记录，比较新增证据在正确提名、错误提名和所有已知中相对固定未知的 AUROC。第二张表是各方法相对同一基准的全量改判。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r61/results/projection.csv">各阶段与日期的重构检验</a></p><section id="ranks61"></section><section id="flips61"></section><h2>抽去真实模板后，剩余设备还能解释多少？</h2><p>固定每轮的参考原点，按真实身份移除对应模板后重新求解。未知设备原本就没有真实模板。内部模板选错与 R17B 错认两组可能重叠。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r61/results/contribution.csv">真实模板贡献及活跃模板数</a></p><section id="removed61"></section><h2>复核持续放行的记录，能拦下多少未知？</h2><p>第 60 轮。以第 59 轮功放版已接收的记录为共同基准。当前复核只看本版，连续复核还保留自上次基础拒绝以来每次检查的结果。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r60/results/intervals.csv">首次触发阶段与日期</a></p><section id="persist60"></section><h2>复核余量更容易识别哪一类错误？</h2><p>在基准已放行的记录中比较与固定未知的排序。最后一列是允许额外损失不超过已知总数 2% 的正确提名时，使用单一分数最多能再拦下的固定未知数量，只用于诊断。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r60/results/active_ranks.csv">分组排序</a></p><section id="rank60"></section><h2>哪些通道相关性有助于区分待恢复设备？</h2><p>第 59 轮。固定第 58 轮等待恢复的同一批正确提名和固定未知。余量比较当前模板和其他候选的相似度。下方新增条数对比第 57 轮，包括此前恢复的持续影响。首批没有等待恢复的记录。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r59/results/witness.csv">分日、分组与逐台剔除</a></p><section id="gram59"></section><section id="gain59"></section><h2>按实际恢复条件校准后，谁又被放行？</h2><p>第 58 轮。原门限与新门限两列为各自放行的记录数。按当前真实身份与外部 R17B 提名分组。新增放行拆成当次由拒转收和上版放行持续至今。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r58/results/effects.csv">分日期与首次恢复批次</a></p><section id="effects58"></section><h2>登记侧仅用等待恢复的伪未知校准</h2><p>展示各阶段登记模拟与实际跨日固定未知的恢复数。首批 6 台无恢复事件。</p><section id="limits58"></section><h2>历史模板恢复和复核能各自改变哪些判定？</h2><p>第 57 轮。计数为该组实际通过的记录。等待恢复需当前过全局门限、旧模板胜出且上版拒绝。全程接收为每个阶段均通过。切换上方原始与恢复路径可更换外部提名。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r57/results/effects.csv">全量及分日</a></p><section id="effects57"></section><h2>门限由哪些登记样本决定？</h2><p>留一设备模拟未知。按证据从高到低排列，上尾包括门限处的首个未通过样本。最后两列比较真正等待恢复的最高分和门限。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r57/results/limit_native.csv">登记重放</a></p><section id="limits57"></section><h2>已知设备在哪一步认错？</h2><p>第 56 轮。每格为已知记录条数，初始 6 台和分批注册的设备分别统计。原生与映射固定相同的八分支余弦排序，R17B 使用实际提名。三者都错的记录，同时受特征、登记模板和评分规则影响。选择上方路径与类数可切换对照。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r56/results/overlap.csv">逐项交集</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r56/results/bottlenecks.csv">新旧组与组内排序</a></p><section id="modules56"></section><h2>哪些未知一直被放行？哪些正确提名被挡住？</h2><p>按判定顺序统计，前三项为拒绝原因，接着两项为接收途径。最后一列是自 6 类起每轮都接收的记录，已计入接收数。6 类时新放行指首次接收。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r56/results/causes.csv">各设备组的完整计数</a></p><section id="causes56"></section><h2>同一模板内，局部校正能分出真假匹配吗？</h2><p>原等权首选相同模板的真实匹配与固定未知配对。首列 AUROC 只比较局部额外校正，后四列分别比较模板分数与全库动态分数，均使用这些记录对。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r56/results/profile.csv">两日与逐台剔除</a></p><section id="local56"></section><h2>同一台未知设备会反复匹配到同一个身份吗？</h2><p>第 55 轮。取两个日期各一条已误收的固定未知，比较是否选中同一身份。第一组为同一台未知设备，第二组为不同设备。各组合可能共享物理记录。按上方原始或恢复路径切换 R17B 提名。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r55/results/recurrence.csv">跨日重复与逐台剔除</a></p><section id="recur55"></section><h2>能否用星上支持预判高风险模板？</h2><p>按模板比较登记时估计的风险与原等权方案上实际误收的数量。正值代表风险越高，通常误收越多。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r55/results/exposure.csv">逐台与分日风险</a></p><section id="risk55"></section><h2>旋转视图中还有新的可用证据吗？</h2><p>第 54 轮。分别比较相位响应的功率与一、二次谐波耦合。下表只看新增证据本身。同模板胜率使用真实设备对应的模板，全库对手则取每条固定未知在全部模板上的最高分。首位占比按并列数均分。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r54/results/harmonic_rank.csv">逐设备分解</a></p><section id="harmTable"></section><h2>频率和 PAMF 选中同一设备时，判断可靠吗？</h2><p>第 53 轮。对每台设备每天的 24 条记录，比较同一包的两组提名与两条不同包的提名。错配保留设备和日期。重合因子越高，两个候选分布越一致。两路外部提名共用此表。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r53/results/family_confirmation.csv">逐台与分日</a></p><section id="familyTable"></section><section id="familyMatch"></section><h2>保住设备差异后，跨日波动还剩多少？</h2><p>第 52 轮，按输入和类别数切换。正值为削弱，负值为放大。分别看线性变换和逐包单位化后相对未校正特征的变化。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r52/results/guard_energy.csv">全部分量</a></p><section id="guardEnergy"></section><h2>哪些模板频繁放行未知设备？</h2><p>按内部匹配赢家统计全程未知设备，显示误收最多的六对。每台 48 条。模板胜率比较同一个注册模板上本机分与未知分，最终胜率比较两台的完整拒识分数。只在评分后计算。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r52/results/claim_separation.csv">下载全部设备对</a></p><section id="guardPairs"></section><h2>正确识别受哪一步制约？</h2><p>第 51 轮。旧组为首批 6 台，新组为之后注册的全部设备。先用真实组别检查各组最高分，再区分纯组别错误和正确组内仍认错。只在评分侧使用真实身份。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r51/modules.md">完整说明与历史最佳比较</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r51/results/bottlenecks.csv">逐组计数</a></p><section id="errors51"></section><h2>冻结 PAMF 特征与 C8 映射</h2><p>固定每台 5 条支持，比较未映射与已映射特征的余弦排序。最后一行的身份取 R17B 实际提名，成员分取独立 R51 拒识器。各行正确接收均沿用同一拒识决定。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r51/results/feature_attribution.csv">几何诊断</a></p><section id="geometry51"></section><h2>地面日期方向也包含设备差异吗？</h2><p>固定末轮，按输入路径切换。表中为单位化前削弱的分量占比，已知与未知分别计算。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r51/results/day_variance.csv">原始分量</a></p><section id="variance51"></section><h2>旧库重估后，哪些包还会重新通过？</h2><p>第 50 轮。要求本批设备能独立解释一次由拒转收。每轮从两种规则各自的历史出发。「联合成功」指注册前拒绝，注册后接收且身份正确。按上方输入路径切换闭集提名。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r50/results/entry_events.csv">逐批配对</a></p><section id="entryJoint"></section><p>全程未知共 480 条，表中只计由拒转收的事件。历史改变后，同一次注册可能出现新的放行。</p><section id="entryFixed"></section><h2>新增误收集中在哪些设备？</h2><p>独立验证模板与 R17B 提名均列出。设备仅用于评分后的误差归因。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r50/results/entry_origins.csv">下载配对表</a></p><section id="entryOrigins"></section><h2>重新接收的未知设备来自哪里？</h2><p>第 49 轮，全程未知 480 条。在更新后的坐标内先复核旧库。原来被拒的记录，重估旧库就能通过的计入「重估」，需要新设备胜出才能通过的计入「准入」。两路提名共用同一拒识决定。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r49/results/openings.csv">逐设备转移</a></p><section id="wccnOpen"></section><h2>对同日登记支持的影响</h2><p>按输入通道和登记数量切换。每台留一条作为探针，其余四条构建模板。胜率对八个分支取均值。「击败全部」要求真实身份分超过所有其他模板。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r49/results/support_wccn.csv">同日支持检查</a></p><section id="wccnSupport"></section><h2>地面传什么，星上存什么</h2><p>第 48 轮。前端已有 PAMF 和 DURA 时，新增地面输入只有原始与恢复两路的 4,288 个均值，FP32 净载荷 16.75 KiB。星上对照只用首批支持求均值。两个版本都只保留本机库的中心和半径，无地面训练样本、逐包特征或身份提名。状态不含前端权重。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r48/results/memory.csv">各阶段开销</a></p><section id="compactSize"></section><section id="compactScores"></section><h2>按登记支持加权能否改善跨日排序</h2><p>第 47 轮。在 RX8 上以六类首日支持为参考，用另外两天的包对复核中心化余弦。按上方原始或恢复路径显示，同一记录可参与多个配对。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r47/results/axis_pairs.csv">逐设备与分量</a></p><section id="axisRows"></section><h2>跨日区分能力能否迁移到未见设备</h2><p>第 46 轮。只用 RX8 两个留出日期配对，分别报告单项信号特征。按上方原始或恢复路径显示，同一记录可参与多个配对。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r46/results/cycle_pairs.csv">逐设备与分量</a></p><section id="cycleRows"></section><h2>镜像特征的跨日检验</h2><p>第 45 轮是 WiSig 专用对照。下表只比较 RX8 源留出两天不同发射记录，按上方原始或恢复路径切换。未见设备为三台源留出设备。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r45/results/mirror_pairs.csv">逐设备配对结果</a></p><section id="mirrorRows"></section><h2>两次测量能否去掉波形距离中的噪声偏差</h2><p>第 44 轮。两组短周期互不重叠，时间均值和二阶矩相同。统计中保留扣除测量误差后小于零的距离。按所选输入路径展示注册支持的单包测量。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r44/results/support_replicate.csv">下载各项重复性</a></p><section id="replicaSupport"></section><p>两次测量的平均偏移占总修正量的比例，以及同组差分的结果。各包的两组互换时，原修正距离保持不变，同组差分需要固定分组顺序。下表只使用注册支持，距离取所有不同包对的均值。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r44/results/support_offset.csv">偏移分解</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r44/results/support_matched.csv">同组差分</a></p><section id="offsetRows"></section><p>逐台删除评分记录后重新按设备平均，比较跨日 AUROC 的变化。差值以百分点计，日期筛选下隐藏。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r44/results/deletion.csv">下载敏感性数据</a></p><section id="replicaDelete"></section><h2>低仰角城市信道的差距由哪一台设备造成</h2><p>第 43 轮。在同一批预测中逐台删除评分记录并重新按类平均。差值为 AUROC 的变化，单位为百分点。区间跨过零时，正负方向对设备选择敏感。下表跟随注册数与场景，日期筛选下隐藏。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r43/results/deletion.csv">下载对照数据</a></p><section id="deleteRows"></section><h2>单包相位变化有多稳定</h2><p>在当前注册支持内，每台轮换留一条，对其余四条取平均误差。当前表按输入路径显示对应波形诊断，实际门控同时用两路。表观斜率量级按时间伸缩模型换算为 ppm，名义误差来自拟合残差。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r43/results/slope_precision.csv">查看估计精度</a></p><section id="slopeRows"></section><section id="ppmRows"></section><h2>只组合第 21 至 34 轮的拒识分，能否达标</h2><p>在同一阶段，如果一条未知的每一列分数都不低于一条已知，逐列单调的接收规则至少会错一条。下表复现第 34 轮时有限权重下界。用 14 轮冻结分数计算，在已知接收和正确损失约束下至少会误收多少条未知。列数含重复对照。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r34/report.md">推导与适用范围</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r34/results/dominance.csv">下载整数证据</a></p><section id="conflictRows"></section><h2>参考设备响应能打破哪些旧冲突</h2><p>逐项加入第 35 轮的单个分数。翻转表示原先冲突的已知和未知记录按这列分数排对顺序。同时判对还要求通过当前门限时接收已知、拒绝未知。这里计的是记录对，同一记录可出现多次。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r35/results/conflicts.csv">下载完整比较</a></p><section id="changeRows"></section><h2>加入新证据后，哪些阶段仍可排除单调组合达标</h2><p>使用同一组更强的整数流检验，比较第 34 至 69 轮结束时的分数。下界是满足两项已知约束时必然误收的最少条数。低于限额只表示目前的证明尚未排除达标。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r35/results/dual.csv">112 和 120 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r36/results/dual.csv">120 和 128 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r37/results/dual.csv">128 和 136 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r38/results/dual.csv">136 和 144 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r39/results/dual.csv">144 和 152 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r40/results/dual.csv">152 和 160 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r41/results/dual.csv">160 和 168 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r42/results/dual.csv">168 和 176 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r43/results/dual.csv">176 和 184 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r44/results/dual.csv">184 和 192 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r45/results/dual.csv">192 和 200 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r46/results/dual.csv">200 和 208 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r47/results/dual.csv">208 和 216 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r48/results/dual.csv">216 和 224 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r49/results/dual.csv">224 和 232 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r50/results/dual.csv">232 和 240 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r51/results/dual.csv">240 和 248 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r52/results/dual.csv">248 和 256 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r53/results/dual.csv">256 和 264 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r54/results/dual.csv">264 和 272 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r55/results/dual.csv">272 和 280 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r56/results/dual.csv">280 和 288 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r57/results/dual.csv">288 和 296 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r58/results/dual.csv">296 和 304 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r59/results/dual.csv">304 和 312 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r60/results/dual.csv">312 和 320 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r61/results/dual.csv">320 和 328 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r62/results/dual.csv">328 和 336 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r63/results/dual.csv">336 和 344 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r64/results/dual.csv">344 和 352 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r65/results/dual.csv">352 和 360 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r66/results/dual.csv">360 和 368 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r67/results/dual.csv">368 和 376 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r68/results/dual.csv">376 和 384 列</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r69/results/dual.csv">384 和 392 列</a></p><section id="jointLimit"></section><h2>六个场景与总体同时达标的必要条件</h2><p>第 41 轮的 168 列冻结分数，包含重复对照。下界是所有约束中最高错误率与相应限额之比的下限。大于 1 表示所有逐列单调的共同判定都会超过至少一项限额。下界小于 1 时还需其他证据。双路共用要求相同拒识决定同时保护两条 R17B 提名。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r41/results/scene_bound.csv">整数证据</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r41/results/p0_scenes.csv">核对 9,408 项实测结果</a></p><section id="sceneBounds"></section><p>第 42 轮加入完整响应投影后，176 列的同口径下界如下。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r42/results/scene_bound.csv">下载整数流证据</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r42/results/p0_scenes.csv">9,856 项工作点复核</a></p><section id="sceneBounds42"></section><p>第 43 轮新增相位轨迹，184 列下界如下。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r43/results/scene_bound.csv">下载联合证据</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r43/results/p0_scenes.csv">10,304 项核验</a></p><section id="sceneBounds43"></section><p>第 44 轮共 192 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r44/results/scene_bound.csv">下载六景联合下界</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r44/results/p0_scenes.csv">10,752 项核验</a></p><section id="sceneBounds44"></section><p>第 45 轮共 200 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r45/results/scene_bound.csv">六景联合下界</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r45/results/p0_scenes.csv">11,200 项核验</a></p><section id="sceneBounds45"></section><p>第 46 轮共 208 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r46/results/scene_bound.csv">六景联合下界</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r46/results/p0_scenes.csv">11,648 项核验</a></p><section id="sceneBounds46"></section><p>第 47 轮共 216 列。连续松弛在 11 类已不足以排除达标。按整条记录加强约束后，11 类恢复路和双路再次排除。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r47/results/integer_scenes.csv">整包约束证据</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r47/results/scene_bound.csv">六景联合下界</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r47/results/p0_scenes.csv">12,096 项核验</a></p><section id="sceneBounds47"></section><p>第 48 轮共 224 列。整包证书高于 1 时排除单调组合可行性，数值仅作预算核验。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r48/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r48/results/p0_scenes.csv">12,544 项核验</a></p><section id="sceneBounds48"></section><p>第 49 轮共 232 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r49/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r49/results/p0_scenes.csv">12,992 项核验</a></p><section id="sceneBounds49"></section><p>第 50 轮共 240 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r50/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r50/results/p0_scenes.csv">13,440 项核验</a></p><section id="sceneBounds50"></section><p>第 51 轮共 248 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r51/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r51/results/p0_scenes.csv">13,888 项核验</a></p><section id="sceneBounds51"></section><p>第 52 轮共 256 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r52/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r52/results/p0_scenes.csv">14,336 项核验</a></p><section id="sceneBounds52"></section><p>第 53 轮共 264 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r53/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r53/results/p0_scenes.csv">14,784 项核验</a></p><section id="sceneBounds53"></section><p>第 54 轮共 272 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r54/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r54/results/p0_scenes.csv">15,232 项核验</a></p><section id="sceneBounds54"></section><p>第 55 轮共 280 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r55/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r55/results/p0_scenes.csv">15,680 项核验</a></p><section id="sceneBounds55"></section><p>第 56 轮共 288 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r56/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r56/results/p0_scenes.csv">16,128 项核验</a></p><section id="sceneBounds56"></section><p>第 57 轮共 296 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r57/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r57/results/p0_scenes.csv">16,576 项核验</a></p><section id="sceneBounds57"></section><p>第 58 轮共 304 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r58/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r58/results/p0_scenes.csv">17,024 项核验</a></p><section id="sceneBounds58"></section><p>第 59 轮共 312 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r59/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r59/results/p0_scenes.csv">17,472 项核验</a></p><section id="sceneBounds59"></section><p>第 60 轮共 320 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r60/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r60/results/p0_scenes.csv">17,920 项核验</a></p><section id="sceneBounds60"></section><p>第 61 轮共 328 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r61/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r61/results/p0_scenes.csv">18,368 项核验</a></p><section id="sceneBounds61"></section><p>第 62 轮共 336 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r62/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r62/results/p0_scenes.csv">18,816 项核验</a></p><section id="sceneBounds62"></section><p>第 63 轮共 344 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r63/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r63/results/p0_scenes.csv">19,264 项核验</a></p><section id="sceneBounds63"></section><p>第 64 轮共 352 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r64/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r64/results/p0_scenes.csv">19,712 项核验</a></p><section id="sceneBounds64"></section><p>第 65 轮共 360 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r65/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r65/results/p0_scenes.csv">20,160 项核验</a></p><section id="sceneBounds65"></section><p>第 66 轮共 368 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r66/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r66/results/p0_scenes.csv">20,608 项核验</a></p><section id="sceneBounds66"></section><p>第 67 轮共 376 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r67/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r67/results/p0_scenes.csv">21,056 项核验</a></p><section id="sceneBounds67"></section><p>第 68 轮共 384 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r68/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r68/results/p0_scenes.csv">21,504 项核验</a></p><section id="sceneBounds68"></section><p>第 69 轮共 392 列。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r69/results/integer_scenes.csv">整包约束</a> · <a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r69/results/p0_scenes.csv">21,952 项核验</a></p><section id="sceneBounds69"></section><h2>降低模板间的相关性能否改善拒识</h2><p>第 41 轮按每个阶段的注册支持估计误匹配分布。以相同 480 条全程未知测相关性，竞争胜率要求已知的真实模板分超过未知的所有模板分。选中阶段显示两种校准方法。模拟预算与实际增量分开统计。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r41/results/conditional_audit.csv">下载诊断</a></p><section id="corrRows"></section><section id="budgetRows"></section><h2>整组响应与单模板响应的比较</h2><p>单列版本假设只有本机峰值代表设备。整组版本用五条支持估计设备跨模板响应的方向，再做普通或白化投影。下表按所选阶段比较真实模板与其他模板的竞争。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r42/results/conditional_audit.csv">整组响应测量</a></p><section id="patternEvidence"></section><h2>模板增多时，未知设备有多少机会匹配到高分</h2><p>用 r39 末轮跨段预测的逐模板证据做离线分析。固定 10 台全程未知，对每条已知强制保留真实模板，其余模板均匀抽取。按所有可能的抽取方式精确平均。选择阶段对应的行会高亮，模板证据始终来自最终库，表中未用分类器或动态边界。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r39/results/gallery_auc.csv">下载四种匹配器与各批分解</a></p><label>已知设备组 <select id="galleryChoice"><option value="all">全部 26 台</option><option value="base">原始六台</option><option value="previous">历史新增十台</option><option value="new">最后十台</option></select></label><section id="galleryRows"></section><h2>集中惩罚组内高分负例，有没有改善模板竞争</h2><p>按上方设备组，比较 r40 各匹配器的同一真实模板胜率和 26 个模板同时竞争时的胜率。后两列把双方都取最高分的胜率按已知一侧的获胜模板拆开。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r40/results/gallery_auc.csv">下载各模板规模的数据</a></p><section id="galleryRows40"></section><h2>各模板的误匹配是否独立</h2><p>固定探针版，每一行用当时的全部已知和同一批 480 条全程未知。对每个已知真实分，比较各模板独立抽取未知与实际共用同一条未知时的胜率。最后一列只统计至少一个模板追平或超过真实分的记录对。此表固定所有设备组。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r40/results/dependence.csv">下载各组与界限</a></p><section id="dependRows"></section><div id="registrationGain"><h2>本次注册带来的排序变化</h2><p>始终以全程未知为参照，比较本批同一组信号在注册前后的 AUROC。注册前两组均为未知，此时只观察两组本身的排序差异。</p><section id="gainRows"></section><h2>响应的整体偏移与形状，哪项与注册变化有关</h2><p>两项分别与同一直接证据联合，每版 48 维。依旧比较本批设备注册前后对固定未知的 AUROC。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r36/results/registration_gain.csv">下载各阶段数据</a></p><section id="profileRows"></section><h2>配对时固定探针或模板对注册收益有何影响</h2><p>两种排序使用相同的 95 维输入，负例仅改变配对顺序。下表用本批入库前后完全相同的信号计算。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r37/results/registration_gain.csv">下载配对数据</a></p><section id="rankRows"></section><h2>双边滤波能否保留同一设备的波形差异</h2><p>两种方法分别用单个系数或五个滤波系数拟合短字段，再用另一段复核。第一张表比较各次注册前后，第二张表只用 26 类注册完成后的 130 条支持，按上方选择显示原始或恢复波形。在同一探针下，从其余同设备与异设备支持各取一条，计算同设备误差更小的概率，平局计一半。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r38/results/support_pairs.csv">下载支持对数据</a></p><section id="transferRows38"></section><section id="signalRows38"></section><h2>同一组支持能否跨段预测</h2><p>使用完整的五条注册支持。下表比较两段分开重建与跨段预测对注册前后排序的影响。</p><section id="transferRows39"></section><p>只用末轮 130 条注册支持，按设备每次留一条。四条支持有九种全部错配的排列。先对齐每条记录的常相位再打乱，可单独检查任意相位引入的错配误差。按上方输入路径展示。</p><section id="signalRows39"></section><h2>成组负例训练后的实际注册变化</h2><section id="transferRows40"></section><h2>边际与条件校准的注册增量</h2><section id="transferRows41"></section><h2>整组响应匹配的注册增量</h2><section id="transferRows42"></section><h2>跨周期相位斜率的注册增量</h2><section id="transferRows43"></section><h2>重复测量修正后的注册增量</h2><section id="transferRows44"></section><h2>镜像三阶差分的注册增量</h2><section id="transferRows45"></section><h2>相干度与复相位的注册增量</h2><section id="transferRows46"></section><h2>参考特征可靠度的注册增量</h2><section id="transferRows47"></section><h2>只存中心与半径的注册增量</h2><section id="transferRows48"></section><h2>类内协方差的注册增量</h2><section id="transferRows49"></section><h2>跨版本新增准入的注册增量</h2><section id="transferRows50"></section><h2>跨日方向软校正的注册增量</h2><section id="transferRows51"></section><h2>登记中心差保护的注册增量</h2><section id="transferRows52"></section><h2>两类信息交叉确认的注册增量</h2><section id="transferRows53"></section><h2>八相位响应的注册增量</h2><section id="transferRows54"></section><h2>模板竞争校正的注册增量</h2><section id="transferRows55"></section><h2>局部校正的注册增量</h2><section id="transferRows56"></section><h2>历史恢复和复核的注册增量</h2><section id="transferRows57"></section><h2>条件恢复校准的注册增量</h2><section id="transferRows58"></section><h2>时域和功放相关核验的注册增量</h2><section id="transferRows59"></section><h2>持续放行复核的注册增量</h2><section id="transferRows60"></section><h2>整库重构的注册增量</h2><section id="transferRows61"></section><h2>逐设备条件证据的注册增量</h2><section id="transferRows62"></section><h2>交叉权重的注册增量</h2><section id="transferRows63"></section><h2>跨设备估计的注册增量</h2><section id="transferRows64"></section><h2>移除首选后的模板一致性与注册</h2><section id="transferRows65"></section><h2>偏好校正与持续注册</h2><section id="transferRows66"></section><h2>登记位移与新增设备的响应</h2><section id="transferRows67"></section><h2>单条支持的影响与注册风险</h2><section id="transferRows68"></section><h2>模板共同响应与持续注册</h2><section id="transferRows69"></section></div><h2>独立拒识与 R17B 提名</h2><p>r21 · 四个阶段各 1,728 条，八个拒识方案共 55,296 个分数。未提供候选、切换原始和恢复提名、反转身份列顺序，所有拒识分完全一致。下表按全体记录统计，提名改变包含未注册设备。</p><section id="headRows"></section>
<h2>带边相位能否纠回已误收信号？</h2><p>r22 · 同一组 480 条全程未知，四种特征使用相同的重放规则。纠回和新增以当前注册规模的 r21 结果为基准，正的净纠回表示未知误收减少。按注册数切换查看。</p>
<section id="edgeRows"></section>
<h2>哪些正确提名在注册后被额外拒绝？</h2><p>r23 · 只看所选 R17B 路径认对、独立验证器全局接受、动态拒绝的记录。前三项归因于该设备第一次注册；若曾通过后又丢失，单独列出。可切换提名路径和注册阶段。</p><section id="birth"></section>
<h2>如果禁止新增放行，还能拒绝多少未知？</h2><p>r23 · 在初始接收且各轮全局都通过时，现有更新规则一定保留接收。按当期未知设备计算这个交集，得到仅修改新增准入时的拒识上限。此处固定全局边界，未约束已知侧，和上方扫描整条曲线的上限含义不同。</p>
<section id="bound"></section>
<h2>复核旧身份带来多少收益和损失？</h2><p>r24 · 固定单设备竞争准入，前四列为 480 条全程未知中的计数。末两列按当前选择的 R17B 提名统计，正确接收损失包含本批新设备。可切换注册阶段查看。</p><section id="withdraw"></section>
<div id="transferBlock"><h2>新身份能挽回多少真设备？</h2><p>r25 · 以 r24 的当前竞争分复核为对照，列出相同注册规模下的额外放行。每一条已知记录按选中提名的正误分解。26 类阶段没有未来未知设备。</p><section id="transfer"></section></div><h2>不同短训练段增加了多少身份信息？</h2><p>r26 · 在 r23 单设备准入基础上加一个 20 点观测窗，三个分支预算相同。比较 480 条固定未知。持续误收按原四频点全局边界在当前及此前各阶段都接收的记录统计。</p>
<section id="windowRows"></section>
<h2>交错周期自监督能纠回共同误收吗</h2><p>以 r26 四种动态方法从首阶段一直共同放行的固定未知为参照。新增误收相对四频点基准。独立匹配首选改变时，R17B 的分类提名仍保持原值。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r27/results/similarity.csv">下载留出相似度</a></p><section id="commonRows"></section><h2>学习跨日身份之后，哪些收益能迁移</h2><p>两套编码器拟合同一批源信号，配对时换用同日或另一日的不同发送包。第一张表只看源端留出接收机的身份匹配 AUROC，与当前注册阶段无关。第二张表追踪当前阶段的固定未知。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r28/results/similarity.csv">查看各台源设备</a></p><section id="calendarAUC"></section><section id="calendarRows"></section><h2>注册时如何校准新设备的匹配分</h2><p>每行显示所选阶段新加入设备使用的系数。旧设备仍沿用各自注册时的系数。正例误伤只统计支持留一时已符合准入条件的新增设备信号。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r29/results/calibration.csv">下载完整系数和预算</a></p><section id="correctRows"></section><h2>旧设备和新增设备，哪组更难区分</h2><p>以相同的 10 台全程未知为参照，分批显示 AUROC。空格表示该批尚未注册。总体按已注册设备数加权，和上方使用当期所有未知的口径不同。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r30/results/fixed_auc.csv">下载四阶段分解</a></p><section id="fixedGroup"></section><div id="orderPanel"><h2>同一台设备提前注册，排序会怎样变化</h2><p>在 26 类支持全部到齐后，按 26 种循环位移重建拒识边界。每行按设备和虚拟位置平均，与相同 10 台全程未知比较。这里逐次计算 AUROC 后平均，R17B 始终使用原始顺序。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r31/results/position.csv">下载 676 条配对</a></p><label>查看设备 <select id="devicePick"></select></label><section id="orderRows"></section></div><div id="rescuePanel"><h2>额外放行的信号来自哪里</h2><p>与实际顺序 peak_event 逐条比较。左侧的放行数只统计注册支持中模拟的初次额外放行，右侧为当前累计仍在额外放行的记录。分类正确性固定按 DURA 提名。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r32/results/origin.csv">下载各模板归因</a></p><section id="rescueRows"></section><h2>复核拦下的是哪一批信号</h2><p>分母是复核前已接受数量，分子是复核后拒绝数量。按与原竞争准入的关系区分原有和额外放行。独立判定与上表共用同批记录。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r33/results/endpoint_trace.csv">逐模板追溯</a></p><section id="edgeLoss"></section></div><h2>跨日波动校正能否迁移</h2><p>前两列率来自源端留出接收机和三台未见设备，后两列面积均用当前实际阶段的同一批固定未知。各版与原基准共用四频点证据。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r34/results/held_tx.csv">逐台源设备</a></p><section id="precisionRows"></section></div><div id="legacy"><h2>历史 R20 配对</h2><p>固定在 26 类和全部查询，保持 r06 的接收判定。原始受扰输入从 514 条正确接收增至 528 条，双路 DURA 从 669 条降至 660 条。两条输入路径的未知拒识分别保持 26.88% 和 28.54%。<a href="../automation_reports/CV-SincNet/20261226-phase2-osr-continual-wisig-s2026092701-r07/results/joint.csv">下载交叉对照</a></p></div><h2>原始报告与状态</h2><div id="links" class="links"></div>
<p>本页只汇总已曝光开发结果。多接收机、多种子及独立注册顺序的正式确认尚未完成。相同物理记录上的重复方法和注册阶段不增加独立样本数。</p>
</main><script id="data" type="application/json">DATA_JSON</script><script>
const $=k=>document.getElementById(k),{rows,links,collisions,rivals,mined,overlap,quality,shared,openings,persistence,independent,spectral,entry,passed,renew,transfers,positions,common,calendar,byday,correction,fixed_auc,order_rows,origin,limits,recheck,precision_auc,metric_held,conflict,changed_edges,gains,tighter,profile_gain,rank_gain,cross_gain,field_pairs,support_gain,field_check,gallery,group_gallery,compete_gain,dependence,conditional_gain,audits,joint_scene,pattern_gain,patterns,next_scene,slope_gain,slope_bound,sensitivity,deletion,slope_stats,replica_gain,replica_bound,replica_stats,replica_delta,replica_offset,replica_matched,mirror_gain,mirror_bound,mirror_pairs,cycle_gain,cycle_bound,cycle_pairs,axis_gain,axis_bound,axis_pairs,compact_gain,compact_bound,compact_size,wccn_gain,wccn_bound,wccn_support,wccn_open,entry_gain,entry_bound,event_diff,origin_pairs,day_gain,day_bound,errors51,geometry51,day_variance,guard_gain,guard_bound,guard_energy,claim_pairs,family_gain,family_bound,family_rows,harmonic_gain,harmonic_bound,harmonic_rows,exposure_gain,exposure_bound,exposure_risk,exposure_repeat,local_gain,local_bound,local_profile,local_modules,local_split,local_causes,renew_gain,renew_bound,renew_effect,renew_limit,wait_gain,wait_bound,wait_effect,gram_gain,gram_bound,gram_witness,interval_gain,interval_bound,interval_stats,interval_rank,projection_gain,projection_bound,projection_stats,projection_drop,mix_gain,mix_bound,mix_stats,mix_archive,mix_jack,crossed_gain,crossed_bound,crossed_stats,crossed_eff,transfer_gain64,transfer_bound64,transfer_stats64,transfer_attr64,modules64,cohort_gain65,cohort_bound65,cohort_stats65,cohort_parts65,cohort_single65,paired65,pref_gain66,pref_bound66,pref_stats66,pref_check66,pref_score66,pref_pairs66,off_gain67,off_bound67,off_stats67,off_detail67,off_rank67,off_pairs67,shot_gain68,shot_bound68,shot_effect68,shot_changes68,shot_rank68,shot_pairs68,shot_match68,duo_gain69,duo_bound69,duo_mass69,duo_match69,duo_flips69,duo_mask69,duo_role69}=JSON.parse($('data').textContent)
$('subset').innerHTML=[...new Set(rows.map(r=>r.subset))].map(x=>'<option value="'+x+'">'+(x==='all'?'全部日期与场景':x)+'</option>').join('')
$('links').innerHTML=[...links].reverse().map(x=>'<div>'+x.ver+' '+x.title+'　<a href="'+x.folder+(x.ver==='r17'?'/compare.corrected.html':'/compare.html')+'">交互表</a> · <a href="'+x.folder+'/report.md">报告</a></div>').join('')
const pct=x=>x==null?'—':(x*100).toFixed(2),max=(r,k)=>Math.max(...r.map(x=>x[k]??0))
function table(id,head,entries){
 $(id).innerHTML='<table><thead><tr>'+head.map(t=>'<th>'+t+'</th>').join('')+'</tr></thead><tbody>'+entries.map(([hi,...row])=>'<tr class="'+(hi?'focus':'')+'">'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>'
}
function bar(x,t){return '<div class="graph"><div class="bar"><div class="mark" style="width:'+100*x+'%"></div><div class="line" style="left:'+t+'%"></div></div>'+pct(x)+'</div>'}
function update(){
 const q=rows.filter(x=>x.head===$('head').value&&x.path===$('path').value&&x.subset===$('subset').value),n=+$('n').value,now=q.filter(x=>x.n===n)
 const pass=now.filter(x=>x.C>=.9&&x.R>=.9&&x.loss!=null&&x.loss<=.02)
 $('result').innerHTML='<b>'+n+' 类　'+pass.length+' / '+now.length+' 行同时达标</b>　关闭拒识的正确率 '+pct(now[0].B)+'%，在已知侧两项约束下最高可达的经验未知拒识率 '+pct(max(now,'upper_R'))+'%。'
 table('top',['路线','已知接收','正确接收','接收错认','正确损失','未知拒识','近邻拒识','固定误收变化','联合成功','开集 H'],now.filter(x=>x.primary).map(x=>[false,x.ver+' '+links.find(a=>a.ver===x.ver).title,...[x.C,x.A,x.W,x.loss,x.R,x.near_reject,x.fixed_delta,x.joint,x.H].map(pct)]))
 table('limits',['类别数','最高 AUROC','约束下最高拒识率','闭集正确率'],[6,11,16,26].map(i=>{const g=q.filter(x=>x.n===i);return [i===n,i,bar(max(g,'auc'),81),bar(max(g,'upper_R'),90),pct(g[0].B)]}))
 $('cfo').hidden=$('head').value!=='R42'||$('subset').value!=='all'
 const f=collisions.filter(t=>t.path===$('path').value)
 table('frequency',['注册数','已知多邻居 %','未知多邻居数','未知多邻居 %','未知有效邻居均数','真设备覆盖 %','多邻居未知误收 %'],[6,11,16,26].map(i=>{
  const get=(r,g)=>f.find(t=>+t.n===i&&t.role===r&&t.neighbors===g)
  const u=get('permanent','multiple')
  return [n===i,i,pct(get('known','multiple').mass),u.count+' / 480',pct(u.mass),(+get('permanent','all').effective).toFixed(2),pct(get('known','all').true_near),pct(u.agreement_update_accept)]
 }))
 const labels={ordinary:'原始表征',aligned:'去频偏表征',ordinary_freq:'原始 + 频偏',aligned_freq:'去偏 + 频偏',response_freq:'去偏 + 频偏 + 响应'}
 const pool=rivals.filter(t=>t.path===$('path').value&&+t.n===n)
 table('rivals',['匹配依据','已知全体 %','旧六类 %','后注册设备 %','R42 认对 %','R42 错认 %','验证分首位正确 %'],Object.keys(labels).map(k=>{
  const find=r=>pool.find(v=>v.role===r&&v.arm===k)
  return [k==='response_freq',labels[k],...['known','old','enrolled','correct','mistaken'].map(g=>pct(find(g).frequency_rival_win||null)),pct(find('known').top_identity)]
 }))
 const minedLabels={ordinary_freq:'原始 + 频偏',closest:'仅最近错类',joint:'均匀错配',mined:'频偏近邻加权',corrected:'加权 + 似然修正'}
 const trial=mined.filter(t=>t.path===$('path').value&&+t.n===n)
 table('mined',['匹配依据','已知全体 %','旧六类 %','后注册设备 %','R42 认对 %','R42 错认 %','验证分首位正确 %'],Object.keys(minedLabels).map(k=>{
  const find=r=>trial.find(v=>v.role===r&&v.arm===k)
  return [k==='corrected',minedLabels[k],...['known','old','enrolled','correct','mistaken'].map(g=>pct(find(g).frequency_rival_win||null)),pct(find('known').top_identity)]
 }))
 const groupNames={both:'两路均接收',neither:'两路均拒绝',raw_only:'仅原始接收',restored_only:'仅恢复接收'}
 table('overlap',['单路对照','记录数','等权平均','联合拟合','加入变化方向','变化方向及动态准入'],overlap.filter(t=>+t.n===n).map(t=>[t.event==='both',groupNames[t.event],t.count,t.mean,t.joint,t.change,t.change_update]))
 $('qualityBox').hidden=$('head').value!=='R42'
 const roleNames={known:'已知',unknown:'全部未知',permanent:'全程未知'}
 table('quality',['设备组','记录数','DURA 平均权重 %','原始权重过半 %','固定权重接收 %','联合质量接收 %'],quality.filter(t=>+t.n===n&&t.subset===$('subset').value).map(t=>[t.role==='unknown',roleNames[t.role],t.count,...[t.mean_weight,t.raw_favored,t.fixed_accept,t.pair_accept].map(pct)]))
 table('shared',['发射机','两路均放行','无辅助 + 加权','匿名辅助','匿名辅助 + 加权'],shared.filter(x=>+x.n===n).sort((u,v)=>+v.both-+u.both).map(x=>[+x.both>=40,x.tx,x.both,x.known_hard_update,x.exposed_update,x.hard_update]))
 table('openings',['扩库','更新方法','更新前','持续误收','新增','纠回','更新后','净增'],[11,16,26].flatMap((j,i)=>['joint_update','event_odds'].map(k=>{
  const part=openings.filter(x=>+x.n===j&&x.arm===k)
  const sum=key=>part.reduce((v,x)=>v+Number(x[key]),0)
  return [n===j,[6,11,16][i]+' → '+j,k==='event_odds'?'事件重放':'原动态',...['before','kept','opened','closed','after'].map(sum),pct((sum('opened')-sum('closed'))/sum('count'))]
 })))
 const bank=persistence.filter(t=>+t.n===n)
 const high=new Set(bank.filter(t=>t.r19_accepted==='True').sort((a,b)=>+b.incoming-+a.incoming).slice(0,Math.floor(n/2)).map(t=>t.tx))
 table('persistent',['模板组','r19 决定','记录数','原动态','查询校正','模板校正','双侧校正'],[true,false].flatMap(hi=>['True','False'].map(flag=>{
  const part=bank.filter(x=>x.r19_accepted===flag&&high.has(x.tx)===hi)
  return [flag==='True',hi?'高':'低',flag==='True'?'接收':'拒绝',...['count','joint_update','query_update','template_update','reciprocal_update'].map(k=>part.reduce((s,r)=>s+Number(r[k]),0))]
 })))
 $('headCheck').hidden=$('head').value!=='R17B'||$('subset').value!=='all'
 $('legacy').hidden=$('head').value!=='R20'
 const families={primary_sign:'各轮主版判定',all_sign:'全部二值判定',primary_score:'各轮主版裕量',all_score:'全部连续裕量'}
 table('conflictRows',['输入','列数','不相交冲突','最多允许误收','至少误收','拒识上界','双 90% 及损失约束'],conflict.filter(r=>+r.n===n&&r.path===$('path').value).map(r=>[r.family==='all_score',families[r.family],r.columns,r.disjoint,r.unknown_limit,r.forced_unknown,pct(+r.ceiling_R),+r.excluded?'已排除':'证据不足']))
 table('headRows',['类数','提名改变','其中已接收','门控分变化'],independent.map(a=>[a[0]===n,...a]))
 const edgeNames={event_odds:'基准',occupied_event:'增加占用频点',guard_event:'再加带边功率',quartet_event:'再加四频点相位'}
 const edgePart=spectral.filter(r=>+r.n===n)
 table('edgeRows',['特征','原已误收','其中仍误收','纠回','新增','净纠回','误收总数'],Object.keys(edgeNames).map(k=>{
  const sum=(key,old)=>edgePart.filter(r=>r.prior===old).reduce((v,r)=>v+Number(r[key]),0)
  const a=sum('count','True'),b=sum(k,'True'),c=sum(k,'False')
  return [k==='quartet_event',edgeNames[k],a,b,a-b,c,a-b-c,b+c]
 }))
 const entryLabels={event_odds:'原匹配重放',quartet_event:'四频点重放',odds_protect:'组赔率保护',peak_event:'单设备竞争',peak_protect:'单设备竞争保护',consensus:'双证据保护'}
 table('birth',['动态规则','首次全局未过','首次原有组胜出','首次准入界拦截','后续丢失','合计'],Object.keys(entryLabels).map(k=>{
  const part=entry.filter(x=>x.arm===k&&+x.n===n&&x.path===$('path').value)
  return [k==='consensus',entryLabels[k],...['entry_global','entry_old','entry_budget','later_lost','extra_reject'].map(key=>part.reduce((s,r)=>s+Number(r[key]),0))]
 }))
 table('bound',['注册数','当期未知','原匹配全程通过','原匹配上限 %','四频点全程通过','四频点上限 %','两者全程通过'],[6,11,16,26].map(i=>{
  const group=g=>passed.filter(r=>r.global_rule===g&&+r.n===i)
  const sum=(g,k)=>group(g).reduce((v,r)=>v+Number(r[k]),0)
  const mean=g=>sum(g,'bound')/group(g).length
  return [i===n,i,sum('joint','count'),sum('joint','always'),pct(mean('joint')),sum('quartet','always'),pct(mean('quartet')),sum('joint','both_always')]
 }))
 const choices={renew_peak:'当前竞争分',renew_shift:'竞争压力',renew_both:'双异常才撤销'}
 table('withdraw',['复核规则','原误收','撤销后误收','全程通过记录','其中纠回','少认对','其中本批'],Object.keys(choices).map(k=>{
  const part=renew.filter(x=>x.arm===k&&+x.n===n),permanent=part.filter(x=>x.role==='permanent')
  const sum=(a,key)=>a.reduce((v,r)=>v+Number(r[key]),0)
  const correct='correct_'+$('path').value+'_lost'
  return [k==='renew_both',choices[k],...['control','retained','always','always_removed'].map(z=>sum(permanent,z)),sum(part,correct),sum(part.filter(x=>x.role==='batch'),correct)]
 }))
 $('transferBlock').hidden=n===6
 table('transfer',['交接方式','新增接对','其中本批','新增错认','新增未来误收','新增全程未知误收'],['handover_live','handover_replay'].map(k=>{
  const group=transfers.filter(x=>x.arm===k&&+x.n===n)
  const total=(roles,key)=>group.filter(x=>roles.includes(x.role)).reduce((s,r)=>s+Number(r[key]),0)
  const known=['old','history','batch'],hit=$('path').value+'_hit',correct=total(known,hit)
  return [k==='handover_replay',k==='handover_replay'?'历史重放':'即时交接',correct,total(['batch'],hit),total(known,'extra')-correct,n===26?'—':total(['future'],'extra'),total(['permanent'],'extra')]
 }))
 const slots={peak_event:'原四频点',middle_event:'内部第 6 段',last_event:'末端第 10 段',first_event:'开头第 1 段'}
 const probes=positions.filter(x=>+x.n===n)
 table('windowRows',['窗口','持续误收','其中纠回','全部纠回','新增误收','现有误收'],Object.keys(slots).map(k=>{
  const v=(part,key)=>part.reduce((s,t)=>s+Number(t[key]),0)
  const old=probes.filter(x=>x.prior==='True')
  return [k==='first_event',slots[k],v(old,'always'),v(old,'always')-v(old,'always_'+k),v(old,'count')-v(old,k),v(probes,k)-v(old,k),v(probes,k)]
 }))
 const versions={peak_event:'四频点基准',only_event:'仅混合嵌入',known_event:'加六类嵌入',open_event:'加混合嵌入'}
 table('commonRows',['验证依据','持续共同误收','其中纠回','其中换首选','新增误收','现有误收'],Object.entries(versions).map(([key,name])=>{
  const group=common.filter(r=>+r.n===n&&r.arm===key)
  const tally=k=>group.reduce((s,x)=>s+Number(x[k]),0)
  return [key==='open_event',name,tally('common'),tally('common')-tally('kept'),tally('common_winner_changed'),tally('new_error'),tally('accepted')]
 }))
 table('calendarAUC',['源训练配对','已见设备同日','已见设备跨日','未见设备同日','未见设备跨日'],['same_day','cross_day'].map(network=>[network==='cross_day',network==='cross_day'?'跨日':'同日',...['known','novel'].flatMap(role=>['same','cross'].map(days=>pct(+byday.find(r=>r.network===network&&r.role===role&&r.days===days).auc)))]))
 const calNames={peak_event:'四频点基准',only_event:'仅跨日编码',same_event:'加同日编码',cross_event:'加跨日编码'}
 table('calendarRows',['验证依据','持续共同误收','其中纠回','其中换首选','新增误收','现有误收'],Object.entries(calNames).map(([key,name])=>{
  const group=calendar.filter(r=>+r.n===n&&r.arm===key)
  const tally=k=>group.reduce((s,x)=>s+Number(x[k]),0)
  return [key==='cross_event',name,tally('common'),tally('common')-tally('kept'),tally('common_winner_changed'),tally('new_error'),tally('accepted')]
 }))
 const modelNames={peak_event:'四频点',cross_event:'跨日',scale_event:'单分数校准',fused_event:'双分数校准'}
 table('correctRows',['证据','四频点权重','跨日权重','截距','全局门限','负例实放 / 预算','正例误伤 / 合格'],correction.filter(r=>+r.n===n).map(r=>[r.arm==='fused_event',modelNames[r.arm],...['q','cross','offset','global_cut'].map(k=>(+r[k]).toFixed(3)),n===6?'—':r.opened+' / '+r.budget,n===6?'—':r.lost+' / '+r.pos]))
 const cohortsByArm={peak_event:'四频点动态',linear_event:'加线性响应',distortion_event:'加失真残差',combined:'组合全局',combined_event:'组合动态'}
 table('fixedGroup',['方法','初始六类','首批五类','次批五类','末批十类','当期已知总体'],Object.entries(cohortsByArm).map(([key,label])=>{
  const part=fixed_auc.filter(r=>r.arm===key&&+r.n===n)
  return [key==='combined_event',label,...part.map(r=>+r.enrolled?pct(+r.auc_vs_fixed):'—'),pct(+part[0].all_known_vs_fixed)]
 }))
 $('orderPanel').hidden=n!==26
 if(!$('devicePick').options.length){
  $('devicePick').add(new Option('全部 26 台','all'))
  for(const k of [...new Set(order_rows.map(x=>x.tx))])$('devicePick').add(new Option(k,k))
  $('devicePick').onchange=update
 }
 const who=$('devicePick').value
 const slots31=['6','11','16','26']
 const byPosition=who==='all'?[...slots31,'all']:[who]
 const cNames={'6':'原始六类','11':'首批五类','16':'次批五类','26':'末批十类','all':'全部设备'}
 table('orderRows',['实际注册组','虚拟首组','虚拟首批','虚拟次批','虚拟末批','首组减末批（百分点）'],byPosition.map(k=>{
  const part=order_rows.filter(x=>who==='all'?(k==='all'||x.cohort===k):x.tx===who)
  const values=slots31.map(v=>{const rows=part.filter(x=>x.virtual_cohort===v);return rows.reduce((s,r)=>s+Number(r.auc),0)/rows.length})
  return [k==='all'||who!=='all',who==='all'?cNames[k]:who+' · '+cNames[part[0].cohort],...values.map(pct),pct(values[0]-values[3])]
 }))
 $('rescuePanel').hidden=n===6||$('path').value!=='dura'
 const rnames={early_free:'提前，无额外限额',peak_budget:'原始峰值',early_budget:'首组裕量',effect_budget:'移除前后配对差'}
 table('rescueRows',['额外准入','支持放行 / 限额','额外接对','额外错认','额外未来误收','额外固定误收','最大来源模板'],Object.entries(rnames).map(([key,label])=>{
  const b=limits.find(r=>+r.n===n&&r.arm===key)
  const matches=origin.filter(r=>+r.stage===n&&r.arm===key)
  const byrole=k=>matches.filter(r=>r.role===k).reduce((s,r)=>s+Number(r.count),0)
  const tx=new Map()
  for(const v of matches.filter(r=>r.role==='permanent'))tx.set(v.winner,(tx.get(v.winner)||0)+Number(v.count))
  const top=[...tx].sort((a,b)=>b[1]-a[1])[0]
  return [key==='effect_budget',label,b?b.opened+' / '+b.budget:'—',...['correct','wrong','future','permanent'].map(byrole),top?top[0]+'（'+top[1]+'）':'—']
 }))
 const endpointArms={genuine_min:'同设备最低',impostor_max:'异设备最高',safe_midpoint:'有间隙取中点'}
 table('edgeLoss',['端点复核','原未知误收','额外未知误收','原接对损失','额外接对损失','原错认拦截','额外错认拦截'],Object.entries(endpointArms).map(([key,label])=>{
  const part=recheck.filter(r=>r.arm===key&&+r.n===n)
  return [key==='safe_midpoint',label,...['permanent','correct','wrong'].flatMap(kind=>['original','extra'].map(group=>{
   const subset=part.filter(x=>x.role===kind&&x.prior===group)
   const sum=k=>subset.reduce((t,r)=>t+Number(r[k]),0)
   return sum('count')?sum('lost')+' / '+sum('count'):'—'
  }))]
 }))
 const metricLabels={peak_event:'四频点',plain_event:'加普通距离',packet_event:'加日内度量',day_event:'加跨日度量'}
 table('precisionRows',['方法','源留出 AUROC','源留出拒识','本批对固定未知 AUROC','当期对固定未知 AUROC'],Object.entries(metricLabels).map(([key,label])=>{
  const held=metric_held.find(r=>r.method===key)
  const current=precision_auc.find(r=>r.arm===key&&+r.n===n&&+r.cohort===n)
  return [key==='day_event',label,...[held.novel_auc,held.novel_reject,current.auc_vs_fixed,current.all_known_vs_fixed].map(z=>pct(+z))]
 }))
 const changeNames={peak_event:'四频点动态',direct_event:'校准直接分',relation_event:'仅相对响应',combined_event:'联合'}
 const parts35=Object.entries(changeNames)
 table('changeRows',['方法','原冲突数','顺序翻转','同时判对','剩余冲突','不相交冲突'],parts35.map(([key,label])=>{
  const r=changed_edges.find(v=>+v.n===n&&v.extra===key&&v.path===$('path').value)
  return [key==='combined_event',label,r.before,r.reversed,r.joint,r.after,r.matching]
 }))
 $('registrationGain').hidden=n===6
 table('gainRows',['方案','注册前','注册后','变化（百分点）'],parts35.map(([key,label])=>{
  const r=gains.find(v=>+v.to===n&&v.arm===key)
  return [key==='combined_event',label,...['before','after','gain'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('galleryRows',['模板数','真实分胜未知最高分','双方最高分 AUROC','真实模板贡献','其他模板贡献'],gallery.filter(r=>r.matcher==='shared_weights'&&r.cohort===$('galleryChoice').value).map(r=>[+r.gallery===n,r.gallery,...['true_vs_max','max_auc','win_true','win_other'].map(k=>pct(+r[k]))]))
 const widths=[...new Set(tighter.map(r=>+r.columns))].sort((a,b)=>a-b)
 table('jointLimit',['类数','误收限额',...widths.map(x=>x+' 列下界'),widths.at(-1)+' 列拒识上界','排除达标'],[6,11,16,26].map(size=>{
  const v=tighter.filter(r=>+r.n===size&&r.path===$('path').value).sort((a,b)=>+a.columns- +b.columns)
  const current=v.at(-1)
  return [n===size,size,current.unknown_limit,...v.map(x=>x.forced_unknown),pct(+current.ceiling_R),+current.excluded?'是':'证据不足']
 }))
 const r36names={peak_event:'四频点',combined_event:'联合',level_event:'平均偏移',shape_event:'中心化形状'}
 table('profileRows',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r36names).map(([key,label])=>{
  const r=profile_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='shape_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 const r37names={peak_event:'四频点',combined_event:'联合',probe_event:'同一探针',template_event:'同一模板'}
 table('rankRows',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r37names).map(([key,label])=>{
  const r=rank_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='template_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 const r38names={peak_event:'四频点',combined_event:'联合',scalar_event:'单抽头',cross_event:'五抽头'}
 table('transferRows38',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r38names).map(([key,label])=>{
  const r=cross_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='cross_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('signalRows38',['滤波器','比较段','同设备中位误差','异设备中位误差','配对 AUROC','同探针正确排序'],field_pairs.filter(r=>r.path===$('path').value).map(r=>[r.field==='held',r.taps+' 抽头',r.field==='held'?'留出字段':'拟合字段',(+r.same_median).toFixed(5),(+r.different_median).toFixed(5),pct(+r.auc),pct(+r.within_probe_auc)]))
 const r39names={peak_event:'四频点',combined_event:'联合',separate_event:'分别重建',shared_event:'跨段预测'}
 table('transferRows39',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r39names).map(([key,label])=>{
  const r=support_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='shared_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 const modes={own:'分别重建',paired:'原配对',shuffled:'直接错配',aligned_shuffled:'相位对齐后错配'}
 table('signalRows39',['预测段','配对','同设备中位误差','异设备中位误差','同探针正确排序','最近模板正确率'],field_check.filter(r=>r.path===$('path').value).map(r=>[r.method==='paired',r.predicted==='short'?'短字段':'长字段',modes[r.method],(+r.same_median).toFixed(5),(+r.other_median).toFixed(5),pct(+r.within_probe_auc),pct(+r.rank1)]))
 const r40names={peak_event:'四频点',combined_event:'联合',template_list_event:'固定模板',probe_list_event:'固定探针'}
 table('transferRows40',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r40names).map(([key,label])=>{
  const r=compete_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='probe_list_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 const competingNames={quartet:'四频点',combined:'联合',template_list:'固定模板',probe_list:'固定探针'}
 table('galleryRows40',['匹配器','单模板胜率','真实分胜 26 模板','双方最高分 AUROC','真实模板贡献','其他模板贡献'],Object.entries(competingNames).map(([key,label])=>{
  const rowsForGroup=group_gallery.filter(r=>r.cohort===$('galleryChoice').value&&r.matcher===key)
  const full=rowsForGroup.find(r=>+r.gallery===26)
  return [key==='probe_list',label,pct(+rowsForGroup.find(r=>+r.gallery===1).true_vs_max),...['true_vs_max','max_auc','win_true','win_other'].map(k=>pct(+full[k]))]
 }))
 table('dependRows',['类数','未知随机单模板','独立同分布','分模板独立','实际共同观测','差值（百分点）','触发模板均数'],dependence.filter(r=>r.matcher==='probe_list'&&r.population==='all').map(r=>[n===+r.n,r.n,pct(+r.random_single),pct(+r.iid),pct(+r.independent),pct(+r.observed),pct(r.observed-r.independent),(+r.mean_exceedances_if_failed).toFixed(2)]))
 const r41names={peak_event:'四频点',combined_event:'联合',marginal_event:'边际校准',conditional_event:'条件残差'}
 table('transferRows41',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r41names).map(([key,label])=>{
  const r=conditional_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='conditional_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds',['类数','原始下界','恢复下界','双路共用下界','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>joint_scene.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const activeAudits=audits.filter(r=>+r.n===n)
 table('corrRows',['方法','相关系数均方根','真实分均值','未知分标准差','同模板胜率','竞争胜率'],activeAudits.map(r=>[r.matcher==='conditional',r.matcher==='conditional'?'条件残差':'边际校准',...['rms_corr','positive_mean','unknown_sd'].map(k=>(+r[k]).toFixed(3)),pct(+r.same_template_auc),pct(+r.true_vs_max)]))
 table('budgetRows',['方法','模拟未知','机会','预算','模拟新增','真实新增','真实关回','净增幅（百分点）'],activeAudits.map(r=>[r.matcher==='conditional',r.matcher==='conditional'?'条件残差':'边际校准',...['deleted','eligible','budget','granted','opened','closed'].map(k=>n===6?'—':+r[k]),n===6?'—':pct((r.opened-r.closed)/480)]))
 const r42names={peak_event:'四频点',combined_event:'联合',pattern_event:'普通投影',whitened_event:'白化投影'}
 table('transferRows42',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r42names).map(([key,label])=>{
  const r=pattern_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='whitened_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds42',['类数','原始下界','恢复下界','双路共用下界','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>next_scene.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const names42={marginal:'单列边际',conditional:'单列条件',pattern:'整组普通',whitened:'整组白化'}
 table('patternEvidence',['匹配','真实分均值','未知分标准差','同模板胜率','竞争胜率','首位匹配正确','真实新增','真实关回'],[...activeAudits,...patterns.filter(r=>+r.n===n)].map(r=>[r.matcher==='whitened',names42[r.matcher],(+r.positive_mean).toFixed(2),(+r.unknown_sd).toFixed(2),pct(+r.same_template_auc),pct(+r.true_vs_max),pct(+r.winner_hit),n===6?'—':+r.opened,n===6?'—':+r.closed]))
 const r43names={peak_event:'四频点',combined_event:'联合',even_event:'偶对称',signed_event:'有符号'}
 table('transferRows43',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r43names).map(([key,label])=>{
  const r=slope_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='signed_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds43',['类数','原始下界','恢复下界','双路共用下界','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>slope_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const deleted=deletion.filter(x=>+x.n===n&&x.scene===$('subset').value)
 $('deleteRows').hidden=!deleted.length
 table('deleteRows',['比较','已知条数','未知条数','AUROC 差值','删一台已知','删一台未知','改善设备对'],deleted.map(r=>[r.arm==='signed_event'&&r.reference==='peak_event',r43names[r.arm]+' 对 '+r43names[r.reference],r.known_records,r.unknown_records,pct(+r.gain),pct(+r.known_min)+' 至 '+pct(+r.known_max),pct(+r.unknown_min)+' 至 '+pct(+r.unknown_max),r.positive_cells+' / '+r.total_cells]))
 const components43={linear:'线性斜率',quadratic:'二次项',dispersion:'剩余波动'}
 table('slopeRows',['方向','分量','本机优于另一台的比例','严格首位命中率'],slope_stats.filter(r=>r.side===$('path').value&&+r.n===n).map(r=>[r.direction==='signed',r.direction==='signed'?'有符号':'偶对称',components43[r.component],pct(+r.within_probe_auc),pct(+r.strict_top_one)]))
 table('ppmRows',['类数','绝对斜率中位数','名义标准误中位数','同设备标准差','各设备均值标准差'],sensitivity.filter(r=>r.side===$('path').value).map(r=>[+r.n===n,r.n,...['median_abs_ppm','median_nominal_se_ppm','within_sd_ppm','means_sd_ppm'].map(k=>(+r[k]).toFixed(2))]))
 const r69names={peak_event:'四频点',pa_event:'功放基准',tail_match:'原次选',pair_full:'完整配对',pair_additive:'对角与两端',pair_only:'纯配对'}
 table('transferRows69',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r69names).slice(0,6).map(([key,label])=>{
  const r=duo_gain69.find(v=>+v.to===n&&v.arm===key)
  return [key==='pair_only',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds69',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>duo_bound69.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const sel69=r=>+r.n===n&&r.path===$('path').value
 const modesRole69={mask:'只遮挡末端',rows:'去掉探针行',center:'再缩小投影',joint:'统计前去掉行列'}
 table('role69',['排除位置','模拟未知','全程未知','均值差（百分点）','绝对差（百分点）','模拟分下降台数'],Object.entries(modesRole69).map(([key,label])=>{
  const a=duo_role69.filter(r=>+r.n===n&&r.subset==='all'&&r.arm===key)
  const avg=f=>pct(a.reduce((s,v)=>s+f(v),0)/a.length)
  return [key==='joint',label,avg(v=>+v.pseudo_auc),avg(v=>+v.fixed_auc),avg(v=>+v.gap),avg(v=>Math.abs(+v.gap)),a.filter(v=>+v.delta_pseudo<0).length+' / '+n]
 }))
 const g69={hit:'已知认对',miss:'已知错认',fixed:'误收固定未知'}
 table('mask69',['日期','模拟未知','真实未知','平均差（百分点）','模拟更易的位置'],['all','2021_03_15','2021_03_23'].map(day=>{
  const data=duo_mask69.filter(v=>+v.n===n&&v.subset===day)
  const avg=k=>pct(data.reduce((a,v)=>a+(+v[k]),0)/data.length)
  return [day==='all',day==='all'?'两日合计':day.slice(5).replace('_','/'),avg('pseudo_auc'),avg('fixed_auc'),avg('gap'),data.filter(v=>+v.gap>0).length+' / '+data.length]
 }))
 table('mass69',['组别','记录数','原全局通过','移去第一名','移去前两名','固定分母移去第一名','平均有效候选数'],duo_mass69.filter(r=>sel69(r)&&r.subset==='all').map(r=>[r.group==='fixed',g69[r.group],r.count,r.global_pass,r.remaining_one,r.remaining_two,r.fixed_denominator,(+r.effective).toFixed(2)]))
 const records69=duo_match69.filter(r=>sel69(r)&&r.subset==='all')
 const modes69=duo_flips69.filter(r=>sel69(r)&&r.subset==='all')
 table('share69',['增量','认对组','同首选认对','错认组','同首选错认','同首选且分差匹配的错认'],modes69.map(v=>{
  const win=(g,m)=>pct(+records69.find(r=>r.arm===v.arm&&r.group===g&&r.matching===m).win)
  return [v.arm==='pair_only',r69names[v.arm],win('hit','all'),win('hit','same_top'),win('miss','all'),win('miss','same_top'),win('miss','both')]
 }))
 table('flips69',['方法','接回正确','损失正确','错认净增','新增未知误收','拦下未知','AUROC 差（百分点）'],modes69.map(r=>[r.arm==='pair_only',r69names[r.arm],r.added_hit,r.removed_hit,r.added_miss-r.removed_miss,r.added_unknown,r.removed_unknown,pct(+r.gain_auc)]))
 const r68names={peak_event:'四频点',pa_event:'功放基准',tail_match:'原次选',absolute_drop:'绝对下降',relative_drop:'相对下降',relative_jack:'相对标准误'}
 table('transferRows68',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r68names).slice(0,6).map(([key,label])=>{
  const r=shot_gain68.find(v=>+v.to===n&&v.arm===key)
  return [key==='relative_jack',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds68',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>shot_bound68.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const sel68=r=>+r.n===n&&r.path===$('path').value
 const parts68=shot_effect68.filter(sel68)
 const g68={hit:'已知认对',miss:'已知错认',fixed:'误收固定未知'}
 const dt68=x=>x==='all'?'两日合计':x.slice(5).replace('_','/')
 table('revoke68',['日期','分组','记录数','首选变化','转拒','恰一次转拒','两者均有','转拒比例（%）'],parts68.map(r=>[r.group==='fixed',dt68(r.subset),g68[r.group],r.count,r.any_switch,r.any_reject,r.just_one_reject,r.both,pct(+r.reject_rate)]))
 const ss68=shot_changes68.filter(sel68)
 table('score68',['方法','认对组','错认组','错认 03/15','错认 03/23','总体 AUROC 差（百分点）'],ss68.filter(r=>r.subset==='all').map(r=>[r.arm==='relative_jack',r68names[r.arm],pct(+r.hit_auc),pct(+r.miss_auc),...['2021_03_15','2021_03_23'].map(k=>pct(+ss68.find(y=>y.subset===k&&y.arm===r.arm).miss_auc)),pct(+r.gain_auc)]))
 table('strata68',['已知分组','条件','可比较配对数','较小下降胜率（%）','较小标准误胜率（%）','主版增量胜率（%）'],shot_match68.filter(r=>sel68(r)&&r.subset==='all'&&['all','both','same_template','same_both'].includes(r.match)).map(r=>[r.match==='both',g68[r.group],({all:'全部配对',both:'分数与分差同组',same_template:'同首选模板',same_both:'三项均匹配'})[r.match],r.pairs,pct(+r.auc_drop),pct(+r.auc_se),pct(+r.auc_jack)]))
 table('flips68',['方法','接回正确','误拒正确','错认净增','新增误收','拦下未知','配对改善','配对退化'],ss68.filter(r=>r.subset==='all').map(r=>[r.arm==='relative_jack',r68names[r.arm],r.added_right,r.removed_right,r.added_wrong-r.removed_wrong,r.added_unknown,r.removed_unknown,r.all_gain,r.all_loss]))
 table('ranks68',['方法','接收上界（%）','正确接收上界（%）','至少涉及已知','至少改变配对','相对原次选 H 差（百分点）'],shot_rank68.filter(r=>sel68(r)&&r.subset==='all'&&+r.target===90&&['tail_match','absolute_drop','relative_drop','relative_jack'].includes(r.arm)).map(r=>{
  const v=shot_pairs68.find(x=>sel68(x)&&x.control==='tail_match'&&x.metric==='H')
  return [r.arm==='relative_jack',r68names[r.arm],pct(+r.ceiling_C),pct(+r.ceiling_A),r.known_changes,r.pair_changes,r.arm==='relative_jack'?(+v.estimate_pp).toFixed(3):'—']
 }))
 const r67names={peak_event:'四频点',pa_event:'功放基准',tail_match:'原次选',pa_tail:'功放单独归一',exact_offset:'逐包解析',support_offset:'登记位移'}
 table('transferRows67',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r67names).slice(0,6).map(([key,label])=>{
  const r=off_gain67.find(v=>+v.to===n&&v.arm===key)
  return [key==='support_offset',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds67',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>off_bound67.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const sel67=r=>+r.n===n&&r.path===$('path').value
 const nr67={quartet:'全局四频点',weighted:'加权全局',...r67names}
 table('rank67',['方法','接收上界（%）','正确接收上界（%）','正确损失下界（百分点）','至少影响的已知条数','至少改变的配对数','占所有配对（%）'],off_rank67.filter(r=>sel67(r)&&r.subset==='all'&&+r.target===90).map(r=>[r.arm==='support_offset',nr67[r.arm],pct(+r.ceiling_C),pct(+r.ceiling_A),pct(+r.minimum_loss),r.known_changes,r.pair_changes,pct(+r.pair_fraction)]))
 const og67={hit:'已知认对',miss:'已知错认',fixed:'固定未知',all:'所有记录'}
 table('bias67',['分组','记录数','登记估计','实际均值','估计偏差','平均绝对误差','缩小误差比例（%）'],off_detail67.filter(r=>sel67(r)&&r.subset==='all').map(r=>[r.group==='fixed',og67[r.group],r.count,...['estimate','actual','signed_error','mae'].map(k=>(+r[k]).toFixed(5)),pct(+r.improved)]))
 table('flips67',['方法','多接对','少接对','新增未知误收','拦下未知','翻转的配对数','AUROC 差（百分点）'],off_stats67.filter(r=>sel67(r)&&r.subset==='all'&&r.control==='tail_match').map(r=>[r.arm==='support_offset',r67names[r.arm],r.right_plus,r.right_minus,r.unknown_plus,r.unknown_minus,r.rank_flips,pct(+r.auc_delta)]))
 table('boot67',['登记位移相对原次选','变化（百分点）','2.5% 分位','97.5% 分位','删一台后最小','最大'],off_pairs67.filter(r=>sel67(r)&&r.control==='tail_match').map(r=>[r.metric==='H',r.metric,...['estimate_pp','p025_pp','p975_pp','delete_min_pp','delete_max_pp'].map(k=>(+r[k]).toFixed(3))]))
 const r66names={peak_event:'四频点',pa_event:'功放基准',pa_mixture:'条件求和',tail_match:'原次选',pa_tail:'功放单独归一',preference_tail:'偏好校正'}
 table('transferRows66',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r66names).slice(0,6).map(([key,label])=>{
  const r=pref_gain66.find(v=>+v.to===n&&v.arm===key)
  return [key==='preference_tail',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds66',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>pref_bound66.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const sel66=r=>+r.n===n&&r.path===$('path').value
 const scalar66=x=>x===''?'—':(+x).toFixed(5)
 const dat66=pref_stats66.filter(sel66)
 const key66={T:'原次选',U:'功放单独归一',V:'偏好校正',bias_only:'只看校正项'}
 table('reference66',['日期','登记对均匀 TV','未知对均匀 TV','未知对登记 TV','方向余弦'],pref_check66.filter(r=>+r.n===n&&r.omitted_tx_index==='-1').map(r=>[r.subset==='all',r.subset==='all'?'两日合计':r.subset.slice(5).replace('_','/'),pct(+r.support_tv),pct(+r.actual_tv),pct(+r.residual_tv),scalar66(r.cosine)]))
 table('parts66',['增量','认对组','错认组','错认 03/15','错认 03/23','删一台未知后最低','最高'],dat66.filter(r=>r.subset==='all'&&key66[r.arm]).map(r=>[r.arm==='V',key66[r.arm],pct(+r.hit_auc),pct(+r.miss_auc),...['2021_03_15','2021_03_23'].map(k=>pct(+dat66.find(y=>y.subset===k&&y.arm===r.arm).miss_auc)),pct(+r.miss_drop_min),pct(+r.miss_drop_max)]))
 table('flips66',['方案','AUROC 差（百分点）','多接对','少接对','拦下固定未知','新增固定误收'],dat66.filter(r=>r.subset==='all'&&r66names[r.arm]).map(r=>[r.arm==='preference_tail',r66names[r.arm],pct(+r.auc_change),r.correct_gain,r.correct_loss,r.fixed_removed,r.fixed_added]))
 const groups66={base_hit:'已接收认对',base_miss:'已接收错认',base_fixed:'已误收固定未知',added_hit:'新接收认对',added_miss:'新接收错认',added_fixed:'新增固定误收'}
 table('penalty66',['组别','条数','解除原惩罚','功放交互','偏好校正','总变化'],pref_score66.filter(r=>sel66(r)&&r.subset==='all'&&groups66[r.group]).map(r=>[r.group==='added_fixed',groups66[r.group],r.records,...['self_penalty','interaction','profile_adjustment','total_shift'].map(k=>scalar66(r[k]))]))
 table('boot66',['主版相对原次选','变化（百分点）','2.5% 分位','97.5% 分位','删一台后最小','最大'],pref_pairs66.filter(r=>sel66(r)&&r.control==='tail_match').map(r=>[r.metric==='H',r.metric,...['estimate_pp','p025_pp','p975_pp','delete_min_pp','delete_max_pp'].map(k=>(+r[k]).toFixed(3))]))
 const r65names={peak_event:'四频点',pa_event:'功放基准',pa_mixture:'条件求和',cohort_level:'公共水平',cohort_match:'模板对齐',tail_match:'求和加次选对齐',rest_only:'仅次选增量'}
 table('transferRows65',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r65names).slice(0,6).map(([key,label])=>{
  const r=cohort_gain65.find(v=>+v.to===n&&v.arm===key)
  return [key==='tail_match',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds65',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>cohort_bound65.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const data65=cohort_stats65.filter(r=>+r.n===n&&r.path===$('path').value)
 const day65=(arm,day)=>data65.find(r=>r.arm===arm&&r.subset===day)
 const all65=data65.filter(r=>r.subset==='all')
 table('cohort65',['增量','认对组','错认组','错认 03/15','错认 03/23','删一台未知后最低','最高'],all65.map(r=>[r.arm==='tail_match',r65names[r.arm],pct(+r.hit_auc),pct(+r.miss_auc),pct(+day65(r.arm,'2021_03_15').miss_auc),pct(+day65(r.arm,'2021_03_23').miss_auc),pct(+r.miss_drop_min),pct(+r.miss_drop_max)]))
 table('flips65',['方案','AUROC 差（百分点）','多接对','少接对','拦下固定未知','新增固定误收'],all65.filter(r=>r.arm!=='rest_only').map(r=>[r.arm==='tail_match',r65names[r.arm],pct(+r.auc_change),r.correct_gain,r.correct_loss,r.fixed_removed,r.fixed_added]))
 const b65=x=>(+x).toFixed(3)
 table('boot65',['对照','指标','差值','2.5% 分位','97.5% 分位','删一台后最小','最大','更高比例（%）'],paired65.filter(r=>+r.n===n&&r.path===$('path').value).map(r=>[r.metric==='H',r.control==='residual_mix'?'条件求和':'条件首选',r.metric,b65(r.estimate_pp),b65(r.p025_pp),b65(r.p975_pp),b65(r.delete_min_pp),b65(r.delete_max_pp),pct(+r.positive_fraction)]))
 const labels65={mixture:'原条件求和',match_only:'匹配分项',pa_level:'功放公共水平',pa_alignment:'功放对齐',unpaired:'随机对应的期望',pa_total:'功放水平加对齐'}
 const pparts=cohort_parts65.filter(r=>+r.n===n&&r.path===$('path').value)
 const lookup65=(term,group,day)=>pct(+pparts.find(r=>r.term===term&&r.group===group&&r.day===day).auc)
 table('parts65',['分项','认对组','错认组','错认 03/15','错认 03/23','全部已知对固定未知'],Object.entries(labels65).map(([key,label])=>[key==='pa_alignment',label,lookup65(key,'hit','all'),lookup65(key,'miss','all'),lookup65(key,'miss','2021_03_15'),lookup65(key,'miss','2021_03_23'),lookup65(key,'all','all')]))
 $('donorBlock65').hidden=n!==26
 const donors65=cohort_single65.filter(v=>v.path===$('path').value&&v.day==='all'&&['hit','miss'].includes(v.group)&&v.comparison!=='all_other_packets')
 const swap65={same_day:'同设备当日其他包',other_day:'同设备另一天',other_device:'当日其他设备'}
 table('donors65',['已知组','替换来源','记录数','原包','换一条','先取平均'],donors65.map(r=>[r.group==='miss',r.group==='miss'?'错认':'认对',swap65[r.comparison],r.records,pct(+r.auc),pct(+r.single_auc),pct(+r.avg_auc)]))
 const r64names={peak_event:'四频点',pa_event:'功放基准',pa_transfer:'功放留出',joint_fit:'联合原强度',joint_equal:'联合等强度',joint_transfer:'联合留出'}
 table('transferRows64',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r64names).map(([key,label])=>{
  const r=transfer_gain64.find(v=>+v.to===n&&v.arm===key)
  return [key==='joint_transfer',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds64',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>transfer_bound64.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const role64={all:'全部已知',old:'初始 6 台',history:'历史新增',batch:'本批新增'}
 const cohorts64=modules64.filter(r=>+r.n===n&&r.path===$('path').value&&role64[r.role]&&(n!==6||r.role==='all'))
 table('modules64',['设备组','条数','原生认对','映射认对','R17B 认对','仅分组错','组内错','正确却拒','正确接收','错认接收'],cohorts64.filter(r=>r.day==='all').map(r=>[r.role==='all',role64[r.role],r.count,r.native,r.mapped,r.head,r.route,r.rank,r.hit_rejected,r.head_live,r.accepted-r.head_live]))
 table('moduleDays64',['日期','设备组','已知接收','原生接对','映射接对','R17B 接对','R17B 相较映射净增','三者都错却接收'],cohorts64.map(r=>[r.role==='all',r.day==='all'?'两日合计':r.day.slice(5).replace('_','/'),role64[r.role],r.accepted,r.native_live,r.mapped_live,r.head_live,r.head_live-r.mapped_live,r.triple_error_live]))
 const data64=transfer_stats64.filter(r=>+r.n===n&&r.path===$('path').value&&r.subset==='all')
 table('levels64',['证据','原强度','采用强度','留出贡献为正','正确增量排序','错认增量排序'],data64.map(r=>[r.arm==='joint_transfer',r64names[r.arm],(+r.fit_strength).toFixed(3),(+r.used_strength).toFixed(3),r.cv_positive+' / '+n,pct(+r.hit_auc),pct(+r.miss_auc)]))
 table('pairs64',['证据','AUROC 差（百分点）','多接对','少接对','拦下固定未知','新增固定误收'],data64.map(r=>[r.arm==='joint_transfer',r64names[r.arm],pct(+r.auc_vs_r62),r.r62_gain,r.r62_loss,r.r62_fixed_removed,r.r62_fixed_added]))
 const attr64=transfer_attr64.filter(r=>+r.n===n&&r.path===$('path').value&&r.day==='all'&&['joint_transfer','residual_mix'].includes(r.arm)&&['hit','miss'].includes(r.group))
 table('attr64',['方法','已知组','记录数','增量 AUROC','移除后','真实候选平均贡献','真实候选居首次数变化'],attr64.map(r=>[r.group==='miss',r.arm==='joint_transfer'?'r64 联合':'r62 功放',r.group==='hit'?'认对':'错认',r.records,pct(+r.delta_auc),pct(+r.without_true_auc),(+r.mean_true_effect).toFixed(5),r.true_top+' → '+r.true_top_after]))
 const r63names={peak_event:'四频点',pa_event:'功放基准',raw_cond_top:'原向低强度首选',raw_cond_mix:'原向低强度求和',cond_raw_top:'条件高强度首选',cond_raw_mix:'条件高强度求和'}
 table('transferRows63',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r63names).map(([key,label])=>{
  const r=crossed_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='cond_raw_mix',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds63',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>crossed_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const show63=r=>+r.n===n&&r.path===$('path').value&&r.subset==='all'
 const factors63={direction:'方向',strength:'强度',scope:'候选范围'}
 table('full63',['轮次','方向','强度','候选','正确接收','未知拒识','H','AUROC','错认增量排序'],crossed_stats.filter(show63).map(r=>[r.arm==='cond_raw_mix',r.run,r.code[0]==='1'?'条件':'原',(+r.strength).toFixed(4),r.code[2]==='1'?'求和':'首选',...['A','R','H','auc','miss_auc'].map(k=>pct(+r[k]))]))
 table('main63',['变化因素','已知接收','正确接收','未知拒识','H','AUROC'],crossed_eff.filter(r=>show63(r)&&factors63[r.term]).map(r=>[r.term==='strength',factors63[r.term],...['C','A','R','H','auc'].map(k=>pct(+r[k]))]))
 const r62names={peak_event:'四频点',pa_event:'功放基准',marginal_top:'无条件首选',marginal_mix:'无条件求和',residual_top:'条件首选',residual_mix:'条件求和'}
 table('transferRows62',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r62names).map(([key,label])=>{
  const r=mix_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='residual_mix',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds62',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>mix_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 $('full62').hidden=n!==26
 const arch62=mix_archive.filter(r=>r.path===$('path').value)
 const max62=(group,k)=>group.reduce((p,q)=>+p[k]>+q[k]?p:q)
 const best62=[['此前最高 H',max62(arch62.filter(r=>+r.run<62),'H')],['第 62 轮主版',arch62.find(r=>+r.run===62&&r.arm==='residual_mix')],['最高 H',max62(arch62,'H')],['最高 AUROC',max62(arch62,'auc')],['已知约束下最高拒识上限',max62(arch62,'upper_R')]]
 table('history62',['口径','实验列','正确接收','未知拒识','H','AUROC','拒识上限'],best62.map(([tag,r])=>[tag==='第 62 轮主版',tag,'r'+r.run+' '+r.arm,...['A','R','H','auc','upper_R'].map(k=>pct(+r[k]))]))
 table('sensitivity62',['相对此前最高 H','H 差（百分点）','逐台去掉已知','逐台去掉未知','增益为正的次数'],mix_jack.filter(r=>r.path===$('path').value&&+r.prior_run<62).map(r=>[r.arm==='residual_mix',r.arm,pct(+r.change),pct(+r.drop_known_min)+' 至 '+pct(+r.drop_known_max),pct(+r.drop_unknown_min)+' 至 '+pct(+r.drop_unknown_max),r.positive+' / 36']))
 const set62=mix_stats.filter(r=>+r.n===n&&r.path===$('path').value&&r.subset==='all')
 table('ranks62',['证据','正确提名','错认提名','全体已知','内部选错','错认平均增量','未知平均增量'],set62.map(r=>[r.arm==='residual_mix',r62names[r.arm],...['hit_auc','miss_auc','known_auc','internal_miss_auc'].map(k=>pct(+r[k])),(+r.target_miss).toFixed(3),(+r.target_fixed).toFixed(3)]))
 table('flips62',['证据','新增正确','损失正确','新增错认','减少错认','新增误收','拦下误收'],set62.map(r=>[r.arm==='residual_mix',r62names[r.arm],r.added_correct,r.removed_correct,r.added_wrong,r.removed_wrong,r.added_fixed,r.removed_fixed]))
 const r61names={peak_event:'四频点',pa_event:'功放基准',ray_set:'单模板',span_set:'无约束整库',gain_set:'额外重构量',cone_set:'非负整库'}
 table('transferRows61',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r61names).map(([key,label])=>{
  const r=projection_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='cone_set',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds61',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>projection_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const group61={known:'全部已知',base_hit:'已收且认对',base_miss:'已收且错认',base_internal_miss:'已收且内部选错',fixed:'固定未知',base_fixed:'已误收固定未知'}
 const dec61=v=>v===''?'—':(+v).toFixed(4)
 table('removed61',['集合','条数','原重构量','抽去后','真实贡献','真实未参与','平均参与数'],projection_drop.filter(r=>+r.n===n&&r.path===$('path').value).map(r=>[r.subset==='base_miss',group61[r.subset],r.records,dec61(r.energy),dec61(r.energy_without_true),dec61(r.mean_delta),r.true_unused||'—',(+r.mean_active).toFixed(2)]))
 const set61=projection_stats.filter(r=>+r.n===n&&r.path===$('path').value&&r.subset==='all')
 table('ranks61',['证据','正确提名','错认提名','全体已知','内部模板也错'],set61.map(r=>[r.arm==='cone_set',r61names[r.arm],...['hit_auc','miss_auc','known_auc','internal_miss_auc'].map(k=>pct(+r[k]))]))
 table('flips61',['证据','新增正确','损失正确','新增错认','减少错认','新增误收','拦下误收'],set61.map(r=>[r.arm==='cone_set',r61names[r.arm],r.added_correct,r.removed_correct,r.added_wrong,r.removed_wrong,r.added_fixed,r.removed_fixed]))
 const r60names={peak_event:'四频点',pa_event:'功放基准',cross_now:'跨分支当前',cross_chain:'跨分支连续',pa_now:'功放当前',pa_chain:'功放连续'}
 table('transferRows60',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r60names).map(([key,label])=>{
  const r=interval_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='pa_chain',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds60',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>interval_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const active60=r=>+r.n===n&&r.subset==='all'&&r.path===$('path').value
 const interval60=interval_stats.filter(active60)
 table('persist60',['方案','原连续误收','拦下连续误收','拦下全部误收','少接对','少接错','仅历史拦下未知'],interval60.filter(r=>r.group==='permanent').map(r=>{
  const count=group=>interval60.find(x=>x.arm===r.arm&&x.group===group).blocked
  return [r.arm==='pa_chain',r60names[r.arm],r.base_continuous,r.blocked_in_continuous,r.blocked,count('hit'),count('miss'),r.inherited_only]
 }))
 const source60={base:'原判定',time:'时域',pa:'功放',cross:'跨分支'}
 table('rank60',['证据','正确提名 AUROC','错误提名 AUROC','全体已知 AUROC','可再拦下的上限'],interval_rank.filter(active60).map(r=>[r.source==='pa',source60[r.source],pct(+r.auc_correct),pct(+r.auc_incorrect),pct(+r.auc_known),r.unknown_under_budget]))
 const r59names={peak_event:'四频点',renew_event:'原联合',conditional_event:'条件恢复',time_event:'时域',pa_event:'功放',bilinear_event:'跨分支'}
 table('transferRows59',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r59names).map(([key,label])=>{
  const r=gram_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='bilinear_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds59',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>gram_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const gr59=gram_witness.filter(v=>+v.n===n&&v.path===$('path').value)
 const fmt59=x=>x===''?'—':pct(+x)
 table('gram59',['分支','正确提名','固定未知','原证据 AUROC','新余量 AUROC','03/15','03/23'],gr59.filter(r=>r.subset==='all').map(r=>[r.arm==='bilinear_event',r59names[r.arm],r.hit,r.unknown,fmt59(r.z_auc),fmt59(r.margin_auc),...['2021_03_15','2021_03_23'].map(day=>fmt59(gr59.find(v=>v.subset===day&&v.arm===r.arm).margin_auc))]))
 table('gain59',['分支','相关性首选正确','新增正确接收','新增错认接收','新增固定未知误收','全程误收'],gr59.filter(r=>r.subset==='all').map(r=>[r.arm==='bilinear_event',r59names[r.arm],r.all_rank1,r.extra_hit,r.extra_wrong,r.extra_unknown,r.always_unknown]))
 const r58names={peak_event:'四频点',weighted_event:'原加权',renew_event:'原联合',review_event:'仅复核',conditional_event:'条件恢复'}
 table('transferRows58',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r58names).map(([key,label])=>{
  const r=wait_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='conditional_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds58',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>wait_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const roles58={hit:'正确提名',miss:'错认',permanent:'固定未知'}
 table('effects58',['集合','总数','原门限','新门限','等待','当次新增','沿用新增','撤回','全程接收'],wait_effect.filter(r=>+r.n===n&&r.subset==='all'&&r.path===$('path').value&&roles58[r.group]).map(r=>[r.group==='permanent',roles58[r.group],r.count,r.base,r.current,r.wait,r.fresh_gain,r.carried_gain,r.lost,r.always]))
 table('limits58',['类别数','伪未知等待','模拟恢复','原门限','条件门限','实际未知等待','实际误收恢复'],wait_effect.filter(r=>r.group==='permanent'&&r.path==='dura'&&r.subset==='all'&&+r.n>6).map(r=>[+r.n===n,r.n,r.support_n,r.fit_errors,(+r.upper).toFixed(3),(+r.new_upper).toFixed(3),r.wait,r.restored]))
 const r57names={peak_event:'四频点',weighted_event:'原加权',recover_event:'仅恢复',review_event:'仅复核',renew_event:'联合'}
 table('transferRows57',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r57names).map(([key,label])=>{
  const r=renew_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='renew_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds57',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>renew_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const roles57={hit:'正确提名',miss:'错认',permanent:'固定未知'}
 table('effects57',['组别','总数','原加权','仅恢复','仅复核','联合','原全程接收','联合全程接收','等待恢复','成功恢复'],renew_effect.filter(r=>+r.n===n&&r.subset==='all'&&r.path===$('path').value&&roles57[r.group]).map(r=>[r.group==='permanent',roles57[r.group],r.count,r.base,r.recovery,r.review,r.both,r.base_always,r.both_always,r.eligible,r.restored]))
 table('limits57',['类别数','伪未知','上尾中已通过','等待恢复','最高名次','等待最高分','恢复门限'],renew_limit.filter(r=>r.kind==='deleted'&&+r.n>6).map(r=>[+r.n===n,r.n,r.total,r.tail_prior+'/'+(+r.budget+1),r.eligible,r.first_blocked_rank,(+r.max_waiting).toFixed(3),(+r.high).toFixed(3)]))
 const r56names={peak_event:'四频点',center_event:'等权',weighted_event:'强度加权',local_event:'局部校正'}
 table('transferRows56',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r56names).map(([key,label])=>{
  const r=local_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='local_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds56',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>local_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const causeLabels={hit:'正确提名',miss:'错误提名',permanent:'固定未知'}
 table('causes56',['版本','集合','总数','全局分低','本批未胜','优势不足','延续接收','新放行','全程接收'],local_causes.filter(r=>+r.n===n&&r.path===$('path').value&&causeLabels[r.group]).map(r=>[r.arm==='local_event',r.arm==='local_event'?'r56':'r55',causeLabels[r.group],r.count,r.global_fail,r.no_new_win,r.odds_fail,r.kept,r.opened,r.always]))
 const m56={all:'全部已知',old:'初始',history:'历史新增',batch:'最近新增'}
 table('modules56',['已知集合','条数','原生认对','映射认对','R17B 认对','三者均错','仅分组错','组内排错','正确却拒','正确接收'],local_modules.filter(v=>+v.n===n&&v.path===$('path').value&&m56[v.role]&&(n!==6||v.role==='all')).map(v=>{
  const u=local_split.find(r=>r.n===v.n&&r.path===v.path&&r.role===v.role)
  return [v.role==='all',m56[v.role],v.count,v.native,v.mapped,v.head,v.triple_error,u.route_only,u.rank_error,u.lost_correct,v.head_live]
 }))
 table('local56',['日期','同模板配对','校正量','模板 r55','模板 r56','动态 r55','动态 r56'],local_profile.filter(r=>+r.n===n).map(r=>[r.subset==='all',r.subset==='all'?'两日合并':r.subset.replaceAll('_','-'),r.pairs,...['auc_bias','auc_initial','auc_adjusted','auc_gate_old','auc_gate_new'].map(k=>pct(+r[k]))]))
 const r55names={peak_event:'四频点',center_event:'等权',share_event:'等量份额',weighted_event:'强度加权'}
 table('transferRows55',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r55names).map(([key,label])=>{
  const r=exposure_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='weighted_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds55',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>exposure_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 table('recur55',['方法','匹配结果','同台重复比例','不同设备重复比例','同台组合数','不同设备组合数'],exposure_repeat.filter(r=>+r.n===n&&(r.choice==='template'||r.choice===$('path').value)).map(r=>[r.arm==='weighted_event',r55names[r.arm],r.choice==='template'?'内部模板':'R17B 提名',pct(+r.same_probability),pct(+r.other_probability),r.same_pairs,r.other_pairs]))
 table('risk55',['方法','风险与误收相关','首日','次日','原误收两日相关','原误收数','校正后误收数'],exposure_risk.filter(r=>+r.n===n).map(r=>[r.arm==='weighted_event',r55names[r.arm],...['rho','rho_first','rho_second','day_rank'].map(k=>(+r[k]).toFixed(3)),r.base_false,r.new_false]))
 const r54names={peak_event:'四频点',center_event:'等权',power_event:'功率',coupling_event:'耦合'}
 table('transferRows54',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r54names).map(([key,label])=>{
  const r=harmonic_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='coupling_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds54',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>harmonic_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const roles54={all:'全部已知',old:'初始设备',history:'历史新增',batch:'本批新增'}
 table('harmTable',['证据','设备集合','同模板胜率','对全库最高分胜率','首位占比','内部赢家变对','内部赢家变错'],['power_event','coupling_event'].flatMap(k=>Object.entries(roles54).flatMap(([role,label])=>{
  const group=harmonic_rows.filter(r=>+r.n===n&&r.arm===k&&(role==='all'||r.role===role))
  if(!group.length)return []
  const sum=f=>group.reduce((t,z)=>t+(+z[f]),0)
  return [[role==='all',r54names[k],label,...['same_template_win','vs_full_max','highest_share'].map(f=>pct(sum(f)/group.length)),sum('new_winner'),sum('lost_winner')]]
 })))
 const r53names={peak_event:'四频点',center_event:'等权',cross_event:'最高分互检',overlap_event:'候选重合'}
 table('transferRows53',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r53names).map(([key,label])=>{
  const r=family_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='overlap_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds53',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>family_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const famStats=(role,k)=>{const group=family_rows.filter(r=>r.role===role&&+r.n===n);return group.reduce((a,r)=>a+(+r[k]),0)}
 const famRoles=[['known','已注册'],['permanent','固定未知']]
 table('familyTable',['查询组','包数','同包选中同一台','跨包错配一致率','同包重合因子','错配重合因子','同选且接收'],famRoles.map(([role,name])=>{
  const sum=k=>famStats(role,k), count=sum('count'), cells=count/24
  return [role==='permanent',name,count,pct(sum('agree')/count),pct(sum('expected_agree')/cells),(sum('mean_factor')/cells).toFixed(3),(sum('expected_factor')/cells).toFixed(3),sum('accepted_agree')]
 }))
 const kn53=k=>famStats('known',k)
 table('familyMatch',['已知设备','神经提名正确','频率提名正确','两组同选数','同选且正确','同选时正确率'],[[true,n,pct(kn53('neural_hit')/kn53('count')),pct(kn53('radio_hit')/kn53('count')),kn53('agree'),kn53('agree_hit'),pct(kn53('agree_hit')/kn53('agree'))]])
 const r52names={peak_event:'四频点',center_event:'等权',day_event:'原软校正',protected_event:'中心保护'}
 table('transferRows52',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r52names).map(([key,label])=>{
  const r=guard_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='protected_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds52',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>guard_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 table('guardEnergy',['方案','阶段','登记中心差异','日内波动','跨日波动','跨日设备差异'],guard_energy.filter(r=>+r.n===n&&r.role==='known'&&r.path===$('path').value).map(r=>[r.mode==='protected',r.mode==='protected'?'中心保护':'软校正',+r.before_unit?'单位化前':'单位化后',...['support','repeat','day','device'].map(k=>pct(Math.abs(r['delta_'+k]/r[k])<1e-10?0:r['delta_'+k]/r[k]))]))
 table('guardPairs',['注册设备','全程未知','未知胜出且放行','对应模板胜率','最终分数胜率'],claim_pairs.filter(r=>+r.n===n).sort((a,b)=>b.unknown_accepted_wins-a.unknown_accepted_wins).slice(0,6).map(r=>[+r.claim_auc<.5,r.registered,r.unknown,r.unknown_accepted_wins,pct(+r.claim_auc),pct(+r.gate_auc)]))
 const r51names={peak_event:'四频点',center_event:'等权',projection_event:'硬投影',day_event:'软校正'}
 table('transferRows51',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r51names).map(([key,label])=>{
  const r=day_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='day_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds51',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>day_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const show51=r=>+r.n===n&&r.path===$('path').value
 const role51={all:'全部已知',old:'初始设备',history:'历史新增',batch:'本批新增'}
 table('errors51',['设备组','已知包数','提名正确','仅组别选错','组内排错','正确却拒绝','正确接收率'],errors51.filter(r=>show51(r)&&r.role in role51).map(r=>[r.role==='all',role51[r.role],r.count,r.hit,r.route_only,r.rank_error,r.lost_correct,pct(r.correct_accept/r.count)]))
 const metric51={mapped_id:'映射 · 身份分支',native_id:'原生 · 身份分支',mapped_eight:'映射 · 八分支',native_eight:'原生 · 八分支',R17B_and_gate:'R17B 与独立拒识'}
 table('geometry51',['方法','身份排第一','已知组别时排第一','正确接收率','成员 AUROC'],geometry51.filter(show51).map(r=>[r.method==='R17B_and_gate',metric51[r.method],pct(r.correct/r.known),pct(r.within_hit/r.known),pct(r.accepted_correct/r.known),pct(+r.auc)]))
 table('variance51',['设备组','方法','削弱包间波动','削弱日期波动','削弱设备间差异'],['known','permanent'].flatMap(g=>['projection','day_soft'].map(m=>{
  const rr=day_variance.filter(r=>r.path===$('path').value&&r.role===g&&r.mode===m),total=k=>rr.reduce((v,r)=>v+(+r[k]),0)
  return [m==='day_soft',g==='known'?'26 台已知':'10 台固定未知',m==='projection'?'硬投影':'软校正',...['repeat','day','device'].map(k=>pct(total('removed_'+k)/total(k)))]
 })))
 const r50names={center_event:'等权',rolling_event:'逐轮重估',witness_event:'独立准入',dual_event:'双重确认'}
 table('transferRows50',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r50names).map(([key,label])=>{
  const r=entry_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='witness_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds50',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>entry_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const events50=role=>event_diff.filter(r=>r.arm==='witness_event'&&r.path===$('path').value&&r.role===role)
 table('entryJoint',['类别变化','原联合成功','共同保留','新获','丢失','当前联合成功','本批总数'],events50('batch').map(r=>[n===+r.to,r.from+'→'+r.to,+r.joint_shared+ +r.joint_loss,r.joint_shared,r.joint_gain,r.joint_loss,+r.joint_shared+ +r.joint_gain,r.count]))
 table('entryFixed',['类别变化','原新增误收','共同误收','被挡住','新出现','当前新增误收','转为拒绝'],events50('permanent').map(r=>[n===+r.to,r.from+'→'+r.to,+r.shared_open+ +r.prevented_open,r.shared_open,r.prevented_open,r.new_open,+r.shared_open+ +r.new_open,r.closed]))
 table('entryOrigins',['类别变化','实际未知','内部匹配模板','R17B 提名','条数'],origin_pairs.map(r=>[n===+r.to,r.from+'→'+r.to,r.unknown,r.winner,r[$('path').value+'_nomination'],r.count]))
 const r49names={peak_event:'四频点',center_event:'等权',fixed_event:'首批固定',rolling_event:'逐轮重估'}
 table('transferRows49',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r49names).map(([key,label])=>{
  const r=wccn_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='rolling_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds49',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>wccn_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 table('wccnOpen',['类别变化','重新接收','来自重估','来自准入','重新拒绝','净增误收','误收率变化'],[11,16,26].map((k,i)=>{
  const group=wccn_open.filter(r=>+r.n===k&&r.role==='permanent')
  const sum=key=>group.reduce((s,r)=>s+(+r[key]),0), d=sum('opened')-sum('closed')
  return [n===k,[6,11,16][i]+'→'+k,sum('opened'),sum('opened_via_refit'),sum('opened_via_admission'),sum('closed'),d,pct(d/480)]
 }))
 const wccnLabels={control:'未变换',fixed:'首批固定',rolling:'逐轮重估'}
 table('wccnSupport',['输入分支','度量','击败随机对手','击败全部','胜者分差','收缩系数','方向与增益 KiB'],wccn_support.filter(r=>+r.n===n&&r.path===$('path').value).map(r=>[r.mode==='rolling',r.group==='native'?'原生':'投影',wccnLabels[r.mode],pct(+r.pair_win),pct(+r.top1),(+r.gap).toFixed(4),(+r.rho).toFixed(3),(+r.operator_bytes/1024).toFixed(1)]))
 const r48names={peak_event:'四频点',combined_event:'联合',target_cap:'星上均值',aggregate_cap:'地面均值'}
 table('transferRows48',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r48names).map(([key,label])=>{
  const r=compact_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='aggregate_cap',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds48',['类数','原始证书','恢复证书','双路共用证书','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>compact_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 table('compactSize',['类别数','均值来源','状态 KiB','中心 KiB','收紧的设备数','初始半径平方中位数','收紧后中位数'],compact_size.map(r=>[+r.classes===n,r.classes,r.mode==='aggregate'?'地面聚合':'星上首批',(+r.bytes/1024).toFixed(1),(+r.center_bytes/1024).toFixed(1),r.tightened,(+r.median_r2).toFixed(3),(+r.median_cap2).toFixed(3)]))
 const compactNames={target_ball:'星上 · 原半径',target_cap:'星上 · 动态',aggregate_ball:'地面 · 原半径',aggregate_cap:'地面 · 动态'}
 table('compactScores',['本切片','已知接收','未知拒识','正确接收','正确损失','AUROC'],now.filter(r=>r.ver==='r48'&&r.arm in compactNames).map(r=>[r.primary,compactNames[r.arm],...['C','R','A','loss','auc'].map(k=>pct(r[k]))]))
 const r47names={peak_event:'四频点',combined_event:'联合',center_event:'等权',reliable_event:'可靠度'}
 table('transferRows47',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r47names).map(([key,label])=>{
  const r=axis_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='reliable_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds47',['类数','原始下界','恢复下界','双路共用下界','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>axis_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const axisNames={center:'等权',reliable:'按可靠度加权'}
 table('axisRows',['特征','六台已知 AUROC','三台未见 AUROC','未见相对已知（百分点）'],Object.entries(axisNames).map(([key,label])=>{
  const [k,u]=['known','novel'].map(role=>+axis_pairs.find(r=>r.path===$('path').value&&r.unit==='all'&&r.role===role&&r.method===key).auc)
  return [key==='reliable',label,pct(k),pct(u),pct(u-k)]
 }))
 const r46names={peak_event:'四频点',combined_event:'联合',modulus_event:'相干模长',complex_event:'复相关'}
 table('transferRows46',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r46names).map(([key,label])=>{
  const r=cycle_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='complex_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds46',['类数','原始下界','恢复下界','双路共用下界','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>cycle_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const cycles={modulus:'相干模长',complex_lag:'复相关',magnitude:'频谱幅度',curvature:'相位曲率'}
 table('cycleRows',['特征','六台已知 AUROC','三台未见 AUROC','未见相对已知（百分点）'],Object.entries(cycles).map(([key,label])=>{
  const [k,u]=['known','novel'].map(role=>+cycle_pairs.find(r=>r.path===$('path').value&&r.unit==='all'&&r.role===role&&r.method===key).auc)
  return [key==='complex_lag',label,pct(k),pct(u),pct(u-k)]
 }))
 const r45names={peak_event:'四频点',combined_event:'联合',antisymmetric_event:'镜像半差',symmetric_event:'镜像半和'}
 table('transferRows45',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r45names).map(([key,label])=>{
  const r=mirror_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='symmetric_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds45',['类数','原始下界','恢复下界','双路共用下界','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>mirror_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 table('mirrorRows',['群体','镜像分量','同机对数','异机对数','同机平均距离','异机平均距离','跨日 AUROC'],mirror_pairs.filter(r=>r.path===$('path').value&&r.unit==='all').map(r=>[r.method==='symmetric',r.role==='novel'?'未见':'已知',r.method==='symmetric'?'半和':'半差',r.same_pairs,r.other_pairs,(+r.same_distance).toFixed(4),(+r.other_distance).toFixed(4),pct(+r.auc)]))
 const r44names={peak_event:'四频点',combined_event:'联合',pooled_event:'均值距离',replicate_event:'重复测量修正'}
 table('transferRows44',['方法','注册前','注册后','变化（百分点）','注册前接收','注册后接收'],Object.entries(r44names).map(([key,label])=>{
  const r=replica_gain.find(v=>+v.to===n&&v.arm===key)
  return [key==='replicate_event',label,...['before','after','gain','accept_before','accept_after'].map(k=>r?pct(+r[k]):'—')]
 }))
 table('sceneBounds44',['类数','原始下界','恢复下界','双路共用下界','双路共用能否排除'],[6,11,16,26].map(k=>{
  const a=['raw','dura','shared'].map(p=>replica_bound.find(r=>+r.n===k&&r.path===p))
  return [n===k,k,...a.map(r=>(+r.lower_ratio).toFixed(5)),+a[2].excluded?'排除':'证据不足']
 }))
 const blocks44={power:'占用功率',projector:'占用频点互谱',edge:'带边与占用互谱'}
 table('replicaSupport',['测量','距离','同机负值率','异机负值率','同机排序胜率','严格首位命中率'],replica_stats.filter(r=>+r.n===n&&r.path===$('path').value).map(r=>[r.arm==='replicate',blocks44[r.component],r.arm==='replicate'?'修正':'均值',...['negative_same','negative_different','within_probe_auc','strict_top_one'].map(k=>pct(+r[k]))]))
 table('offsetRows',['测量','平均偏移占比','均值距离','修正距离','同组差分内积','同组差分异机负值率','同组差分排序胜率'],replica_offset.filter(r=>+r.n===n&&r.path===$('path').value).map(r=>{
  const t=replica_matched.find(t=>+t.n===n&&t.path===r.path&&t.component===r.component)
  return [false,blocks44[r.component],pct(+r.offset_share),...['mean_d0','mean_d1','twice_trace_cross_cov'].map(k=>(+r[k]).toFixed(6)),pct(+t.negative_different),pct(+t.within_probe_auc)]
 }))
 const removed44=replica_delta.filter(x=>+x.n===n&&x.scene===$('subset').value)
 $('replicaDelete').hidden=!removed44.length
 table('replicaDelete',['比较','已知条数','未知条数','AUROC 差值','删一台已知','删一台未知','改善设备对'],removed44.map(r=>[r.arm==='replicate_event'&&r.reference==='pooled_event',r44names[r.arm]+' 对 '+r44names[r.reference],r.known_records,r.unknown_records,pct(+r.gain),pct(+r.known_min)+' 至 '+pct(+r.known_max),pct(+r.unknown_min)+' 至 '+pct(+r.unknown_max),r.positive_cells+' / '+r.total_cells]))
 table('detail',['轮次与方法','已知接收','正确接收','接收错认','正确损失','未知拒识','AUROC','OSCR','开集 H','拒识上限'],now.filter(x=>x.primary||$('scope').value==='all').map(x=>[x.primary,x.ver+'　'+x.arm,...[x.C,x.A,x.W,x.loss,x.R,x.auc,x.oscr,x.H,x.upper_R].map(pct)]))
}
document.querySelectorAll('select').forEach(e=>e.onchange=update);update()
</script></html>"""


if __name__=='__main__':
    build()
