from pathlib import Path
import json
import pytest
import torch
from experiments.osr import budget_pown_pair as m


def test_pairing_is_not_a_replay_of_e50_states():
    for r in m.ROWS:
        c=json.loads(Path(f'configs/osr_budget_{r}.json').read_text())
        m.validate(c)
        for overrides in (dict(policy_run='stale'),dict(ground='wrong'),dict(ground_row='other'),
                          dict(open_fraction=.1),dict(seed=2026092702),dict(shots=5),
                          dict(dates=['2021_03_08','2021_03_01']),dict(classifier='R88')):
            with pytest.raises(ValueError):
                m.validate(dict(c,**overrides))


def test_illegal_tail_or_different_physical_contract_rejected(tmp_path):
    p=tmp_path/'source.json'
    p.write_text('{"split":"F0"}',encoding='utf-8')
    source=tmp_path/'e50'
    f=dict(row='pOwn54_e75',seed=1,base=m.SOURCE,epoch=75,updates=16650,
           parent_source=str(source),target_reads=0,U_truth_read=False)
    done=dict(config=dict(open_extension=f['row'],model_seed=1),source_contract=str(p),updates=5550,
              ancestors=[str(source)],status='SOURCE_FROZEN',target_access=False,U_truth_read=False,head_fit_updates=0)
    m.lineage(f,done,source,dict(split='F0'),1)
    for fr,d,split in ((dict(f,target_reads=1),done,'F0'),(f,dict(done,ancestors=['x']),'F0'),
                       (f,dict(done,U_truth_read=True),'F0'),(f,done,'F1')):
        with pytest.raises(ValueError):
            m.lineage(fr,d,source,dict(split=split),1)


class Reader(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.core=torch.nn.Module()
        self.core.id_backbone=torch.nn.Module()
        self.core.id_backbone.cls_head=torch.nn.Linear(160,6)
        self.response_projection=torch.nn.Linear(160,160)

    def features(self,x):
        return x+self.response_projection(x)

    def classify_features(self,z):
        return self.core.id_backbone.cls_head(z)


def test_orthogonal_readout_preserves_native_logits_and_independent_gradients():
    enc=Reader().eval().requires_grad_(False)
    wrapper=m.OpenReader(enc)
    x=torch.randn(4,160,requires_grad=True)
    native=enc.features(x)
    z=wrapper.features(x)
    torch.testing.assert_close(wrapper.classify_features(z),enc.classify_features(native))
    u=torch.nn.functional.normalize(native,dim=1)
    torch.testing.assert_close((z*u).sum(1),torch.full((4,),.99**.5))
    torch.testing.assert_close(z.norm(dim=1),torch.ones(4))
    torch.testing.assert_close((z-u*(.99**.5))@wrapper.q,torch.zeros(4,6),atol=1.e-6,rtol=0)
    g=torch.autograd.grad(z[0].sum(),x)[0]
    assert g[0].norm()>0 and torch.count_nonzero(g[1:])==0
    with torch.inference_mode():
        a=wrapper.features(x[:1])
        b=wrapper.features(x[1:])
        torch.testing.assert_close(wrapper.classify_features(a),enc.classify_features(native[:1]))
        torch.testing.assert_close(wrapper.classify_features(b),enc.classify_features(native[1:]))


def test_real_radio_comparisons_have_exact_source_row_and_no_state_reuse():
    for run in (81,82,83,84,85,86,87,88,93,94,98,99,101,102,103,104):
        cfg=json.loads(Path(f'configs/osr_pamf_rx_{run}.json').read_text())
        m.validate(cfg)
        for patch in (dict(ground_row=m.TAIL),dict(ground='E50'),dict(export_run=m.EXPORT),
                      dict(export_run=m.NEW_EXPORT if run>=85 else m.SECOND_EXPORT),
                      dict(export_run=m.CHANNEL_EXPORT if run<93 else m.SECOND_EXPORT),
                      dict(export_run=m.GEOMETRY_EXPORT if run<98 else m.CHANNEL_EXPORT),
                      dict(export_run=m.CONTROL_EXPORT if run<101 else m.GEOMETRY_EXPORT),
                      dict(seed=1),dict(replay='other'),dict(scope='target_tuned'),
                      dict(open_fraction=.01-cfg['open_fraction']),dict(held_run='old')):
            with pytest.raises(ValueError):
                m.validate(dict(cfg,**patch))


def test_nonmembers_are_the_30_real_radios_outside_six(monkeypatch):
    import numpy as np
    monkeypatch.syspath_prepend(str(Path('tools').resolve()))
    import pamf_radio_score as check
    y=np.repeat(np.arange(36),48)
    roster=sorted(check.OLD)+[str(i) for i in range(30)]
    pred=np.minimum(y,5)
    score=np.where(y<6,1.,-1.)
    score[6*48]=1
    score[0]=-1
    group=check.initial(y,pred,score,roster)
    assert (group['counts']['unknown'],group['counts']['false'],group['counts']['lost'])==(1440,1,1)
    assert group['devices'][0]['accepted']==1 and sum(x['rejected']for x in group['devices'])==1439
    with pytest.raises(AssertionError):
        check.initial(y,pred,score,roster[::-1])
    states={n:(np.minimum(y,n-1),np.where(y<n,1.,-1.)) for n in check.STAGES}
    states[6]=(pred,score)
    states[8][1][6*48+1]=-1
    items=check.registration(y,states)
    assert items[0]['both']==94 and sum(z['both']for z in items)==958


def test_combined_registration_has_distinct_readers_and_exact_panel(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('tools').resolve()))
    import pamf_radio_score as report
    configs={n:json.loads(Path(f'configs/osr_pamf_rx_{n}.json').read_text()) for n in range(110,126)}
    assert len(m.COMBINED_ROWS)==16 and len(set(c['ground_row'] for c in configs.values()))==8
    for n,c in configs.items():
        m.validate(c)
        assert report.COMBINED_GROUP[n]==(c['ground'],c['open_fraction'])
        assert c['open_fraction']==(.01 if n%2 else 0) and c['ground_row'].endswith('/'+c['ground']+'_e75')
        assert c['ground_row']==configs[n^1]['ground_row']
        for patch in (dict(ground_row=configs[110 if n>=112 else 112]['ground_row']),
                      dict(export_run=m.CONTROL_EXPORT),dict(replay='wrong'),dict(shots=5),
                      dict(open_fraction=.01-c['open_fraction']),dict(ground='E50'),
                      dict(splits=c['splits'][:-1]),dict(scope='target_tuned'),dict(build_support=True)):
            with pytest.raises(ValueError):
                m.validate(dict(c,**patch))
        refs=report.combination_controls(n)
        assert 102 in refs and n not in refs
        assert all(configs[r]['open_fraction']==c['open_fraction'] for r in refs if r!=102)
    assert {110,114,118,122,102}==set(report.combination_controls(112))


def test_role_rows_and_two_frozen_recognizers_stay_distinct(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('tools').resolve()))
    import pamf_radio_score as report
    for n in range(130,140):
        c=json.loads(Path(f'configs/osr_pamf_rx_{n}.json').read_text())
        m.validate(c)
        assert (report.ROLE_GROUP|report.CROSS_GROUP)[n]==(c['ground'],0)
        assert c['run_id']==report.JAN2+str(n)
        if n in (138,139):
            assert c['second_reader'][1]!=c['ground_row']
            assert c['ground_row']==(m.TAIL if n==138 else m.BREPEL)
        for patch in (dict(second_reader=['pOwn54',m.TAIL,'wrong']),dict(ground_row='bad'),
                      dict(export_run='unknown'),dict(open_fraction=.01),dict(build_support=True),
                      dict(capsule='other'),dict(shots=5),dict(seed=1),dict(ground='E50')):
            with pytest.raises(ValueError):
                m.validate(dict(c,**patch))
        if n>=138:
            wrong=dict(c)
            del wrong['second_reader']
            with pytest.raises(ValueError):
                m.validate(wrong)


def test_screened_identity_students_keep_the_same_native_operating_point(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('tools').resolve()))
    import pamf_radio_score as report
    for n in range(144,152):
        c=json.loads(Path(f'configs/osr_pamf_rx_{n}.json').read_text())
        m.validate(c)
        assert report.PROFILE_GROUP[n]==(c['ground'],0)
        assert c['run_id']==report.JAN2+str(n)
        for patch in (dict(ground_row=m.TAIL),dict(export_run=m.ROLE_EXPORT),
                      dict(open_fraction=.01),dict(replay='wrong'),dict(policy='other'),
                      dict(seed=1),dict(second_reader=['pOwn54',m.TAIL,m.EXPORT])):
            with pytest.raises(ValueError):
                m.validate(dict(c,**patch))


def test_joint_candidates_only_admit_frozen_native_readers(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('tools').resolve()))
    import pamf_radio_score as report
    for i,name in enumerate(m.JOINT_NAMES):
        n=154+i
        q=json.loads(Path(f'configs/osr_pamf_rx_{n}.json').read_text())
        m.validate(q)
        assert report.JOINT_GROUP[n]==(name,0)
        assert q['run_id']==report.JAN2+str(n)
        assert q['ground_row']==m.JOINT_SOURCE+'/'+name+'_e75' and q['export_run']==m.JOINT_EXPORT
        for change in (dict(export_run=m.PROFILE_EXPORT),dict(ground_row=m.TAIL),dict(open_fraction=.01),
                       dict(build_support=True),dict(policy='fit'),dict(shots=10),dict(capsule='other')):
            with pytest.raises(ValueError):
                m.validate(dict(q,**change))


def test_rank_native_rows_are_bound_to_frozen_students(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('tools').resolve()))
    import pamf_radio_score as report
    for offset, name in enumerate(m.RANK_NAMES):
        n=164+offset
        q=json.loads(Path(f'configs/osr_pamf_rx_{n}.json').read_text())
        m.validate(q)
        assert report.RANK_GROUP[n]==(name,0)
        assert q['ground_row']==m.RANK_SOURCE+'/'+name+'_e75' and q['export_run']==m.RANK_EXPORT
        for patch in (dict(export_run=m.JOINT_EXPORT),dict(ground_row=m.TAIL),dict(open_fraction=.01),
                      dict(second_reader=['brepel',m.BREPEL,m.CONTROL_EXPORT]),dict(build_support=True),
                      dict(policy='new'),dict(shots=5),dict(capsule='new'),dict(seed=1)):
            with pytest.raises(ValueError):
                m.validate(dict(q,**patch))


def test_switch_native_rows_are_bound_to_frozen_students(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('tools').resolve()))
    import pamf_radio_score as report
    for offset, name in enumerate(m.SWITCH_NAMES):
        n=174+offset
        q=json.loads(Path(f'configs/osr_pamf_rx_{n}.json').read_text())
        m.validate(q)
        assert report.SWITCH_GROUP[n]==(name,0)
        assert q['ground_row']==m.SWITCH_SOURCE+'/'+name+'_e75' and q['export_run']==m.SWITCH_EXPORT
        for patch in (dict(export_run=m.JOINT_EXPORT),dict(ground_row=m.TAIL),dict(open_fraction=.01),
                      dict(second_reader=['brepel',m.BREPEL,m.CONTROL_EXPORT]),dict(build_support=True),
                      dict(policy='new'),dict(shots=5),dict(capsule='new'),dict(seed=1)):
            with pytest.raises(ValueError):
                m.validate(dict(q,**patch))


def test_many_native_rows_are_bound_to_frozen_students(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('tools').resolve()))
    import pamf_radio_score as report
    for offset, name in enumerate(m.MANY_NAMES):
        n=186+offset
        q=json.loads(Path(f'configs/osr_pamf_rx_{n}.json').read_text())
        m.validate(q)
        assert report.MANY_GROUP[n]==(name,0)
        assert q['ground_row']==m.MANY_SOURCE+'/'+name+'_e75' and q['export_run']==m.MANY_EXPORT
        for patch in (dict(export_run=m.JOINT_EXPORT),dict(ground_row=m.TAIL),dict(open_fraction=.01),
                      dict(second_reader=['brepel',m.BREPEL,m.CONTROL_EXPORT]),dict(build_support=True),
                      dict(policy='new'),dict(shots=5),dict(capsule='new'),dict(seed=1)):
            with pytest.raises(ValueError):
                m.validate(dict(q,**patch))


def test_repeat_native_rows_are_bound_to_frozen_students(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('tools').resolve()))
    import pamf_radio_score as report
    for offset, name in enumerate(m.REPEAT_NAMES):
        n=198+offset
        q=json.loads(Path(f'configs/osr_pamf_rx_{n}.json').read_text())
        m.validate(q)
        assert report.REPEAT_GROUP[n]==(name,0)
        assert q['ground_row']==m.REPEAT_SOURCE+'/'+name+'_e75' and q['export_run']==m.REPEAT_EXPORT
        for patch in (dict(export_run=m.JOINT_EXPORT),dict(ground_row=m.TAIL),dict(open_fraction=.01),
                      dict(second_reader=['brepel',m.BREPEL,m.CONTROL_EXPORT]),dict(build_support=True),
                      dict(policy='new'),dict(shots=5),dict(capsule='new'),dict(seed=1)):
            with pytest.raises(ValueError):
                m.validate(dict(q,**patch))


def test_harmonic_native_rows_are_bound_to_frozen_students(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('tools').resolve()))
    import pamf_radio_score as report
    for offset, name in enumerate(m.HARMONIC_NAMES):
        n=210+offset
        q=json.loads(Path(f'configs/osr_pamf_rx_{n}.json').read_text())
        m.validate(q)
        assert report.HARMONIC_GROUP[n]==(name,0)
        assert q['ground_row']==m.HARMONIC_SOURCE+'/'+name+'_e75' and q['export_run']==m.HARMONIC_EXPORT
        for patch in (dict(export_run=m.JOINT_EXPORT),dict(ground_row=m.TAIL),dict(open_fraction=.01),
                      dict(second_reader=['brepel',m.BREPEL,m.CONTROL_EXPORT]),dict(build_support=True),
                      dict(policy='new'),dict(shots=5),dict(capsule='new'),dict(seed=1)):
            with pytest.raises(ValueError):
                m.validate(dict(q,**patch))


def test_twenty_native_rows_are_bound_to_frozen_students(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('tools').resolve()))
    import pamf_radio_score as report
    for offset, name in enumerate(m.TWENTY_NAMES):
        n=222+offset
        q=json.loads(Path(f'configs/osr_pamf_rx_{n}.json').read_text())
        m.validate(q)
        assert report.TWENTY_GROUP[n]==(name,0)
        assert q['ground_row']==m.TWENTY_SOURCE+'/'+name+'_e75' and q['export_run']==m.TWENTY_EXPORT
        for patch in (dict(export_run=m.JOINT_EXPORT),dict(ground_row=m.TAIL),dict(open_fraction=.01),
                      dict(second_reader=['brepel',m.BREPEL,m.CONTROL_EXPORT]),dict(build_support=True),
                      dict(policy='new'),dict(shots=5),dict(capsule='new'),dict(seed=1)):
            with pytest.raises(ValueError):
                m.validate(dict(q,**patch))


def test_trajectory_native_rows_are_bound_to_frozen_students(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('tools').resolve()))
    import pamf_radio_score as report
    for offset, name in enumerate(m.TRAJECTORY_NAMES):
        n=234+offset
        q=json.loads(Path(f'configs/osr_pamf_rx_{n}.json').read_text())
        m.validate(q)
        assert report.TRAJECTORY_GROUP[n]==(name,0)
        assert q['ground_row']==m.TRAJECTORY_SOURCE+'/'+name+'_e75' and q['export_run']==m.TRAJECTORY_EXPORT
        for patch in (dict(export_run=m.JOINT_EXPORT),dict(ground_row=m.TAIL),dict(open_fraction=.01),
                      dict(second_reader=['brepel',m.BREPEL,m.CONTROL_EXPORT]),dict(build_support=True),
                      dict(policy='new'),dict(shots=5),dict(capsule='new'),dict(seed=1)):
            with pytest.raises(ValueError):
                m.validate(dict(q,**patch))


def test_noise_native_rows_are_bound_to_frozen_students(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('tools').resolve()))
    import pamf_radio_score as report
    for offset, name in enumerate(m.NOISE_NAMES):
        n=246+offset
        q=json.loads(Path(f'configs/osr_pamf_rx_{n}.json').read_text())
        m.validate(q)
        assert report.NOISE_GROUP[n]==(name,0)
        assert q['ground_row']==m.NOISE_SOURCE+'/'+name+'_e75' and q['export_run']==m.NOISE_EXPORT
        for patch in (dict(export_run=m.JOINT_EXPORT),dict(ground_row=m.TAIL),dict(open_fraction=.01),
                      dict(second_reader=['brepel',m.BREPEL,m.CONTROL_EXPORT]),dict(build_support=True),
                      dict(policy='new'),dict(shots=5),dict(capsule='new'),dict(seed=1)):
            with pytest.raises(ValueError):
                m.validate(dict(q,**patch))


def test_fine_native_rows_are_bound_to_frozen_students(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('tools').resolve()))
    import pamf_radio_score as report
    for offset, name in enumerate(m.FINE_NAMES):
        n=258+offset
        q=json.loads(Path(f'configs/osr_pamf_rx_{n}.json').read_text())
        m.validate(q)
        assert report.FINE_GROUP[n]==(name,0)
        assert q['ground_row']==m.FINE_SOURCE+'/'+name+'_e75' and q['export_run']==m.FINE_EXPORT
        for patch in (dict(export_run=m.JOINT_EXPORT),dict(ground_row=m.TAIL),dict(open_fraction=.01),
                      dict(second_reader=['brepel',m.BREPEL,m.CONTROL_EXPORT]),dict(build_support=True),
                      dict(policy='new'),dict(shots=5),dict(capsule='new'),dict(seed=1)):
            with pytest.raises(ValueError):
                m.validate(dict(q,**patch))


def test_keep_native_rows_are_bound_to_frozen_students(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('tools').resolve()))
    import pamf_radio_score as report
    for offset, name in enumerate(m.KEEP_NAMES):
        n=270+offset
        q=json.loads(Path(f'configs/osr_pamf_rx_{n}.json').read_text())
        m.validate(q)
        assert report.KEEP_GROUP[n]==(name,0)
        assert q['ground_row']==m.KEEP_SOURCE+'/'+name+'_e75' and q['export_run']==m.KEEP_EXPORT
        for patch in (dict(export_run=m.JOINT_EXPORT),dict(ground_row=m.TAIL),dict(open_fraction=.01),
                      dict(second_reader=['brepel',m.BREPEL,m.CONTROL_EXPORT]),dict(build_support=True),
                      dict(policy='new'),dict(shots=5),dict(capsule='new'),dict(seed=1)):
            with pytest.raises(ValueError):
                m.validate(dict(q,**patch))
