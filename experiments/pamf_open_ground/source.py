"""Use only the original Phase1 runtime, its frozen PAMF and the F0 source roles."""
import json
import sys
from pathlib import Path
import numpy as np


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write(p,data):
    with Path(p).open('x',encoding='utf-8') as f:
        json.dump(data,f,allow_nan=False)


SOURCE_RUN='20261027-phase1-pamf-repl-shuffled-views-m16-r02'
ORDER=[0,5,3,6,2,1,4,7]


def validate_done(done,definition,seed,expected_contract):
    c=done['config']
    require(definition['method_id']=='pamf_tri_sig_time_ssl','Wrong PAMF definition')
    require(done['status']=='SOURCE_FROZEN' and done['epoch']==50 and done['updates']==11100
        and done['target_access'] is False and done['U_truth_read'] is False and done['head_fit_updates']==0,
        'Complete source-only Tri-SIG-TIME SSL required')
    require(c['run_id']==SOURCE_RUN and c['model_seed']==seed and c['view_comparison']['view_count']==3,
        'Wrong original PAMF source run/seed/views')
    require(read(c['source_contract'])==expected_contract,'CHECKPOINT_DATA_CONTRACT_MISMATCH')
    require(c['U_start_epoch']==14 and not c['satellite_concat'] and not c['own_EMA']
        and c['repl_row']['structure']=='SHUFFLE_TIME' and c['repl_row']['L_A'] and c['repl_row']['L_B']
        and c['repl_row']['blocks']==dict(style=True,guard=True,joint=True,extrapolation=True),
        'Ordinary PL or incomplete REPL cannot be called current PAMF')
    for key,value in definition['frozen_REPL_recipe'].items():
        require(c.get(key)==value,'Tri-SIG-TIME SSL mechanism differs: '+key)
    require(done['actual_REPL']['calls']==6660 and done['actual_REPL']['seen']==1701000
        and done['actual_REPL']['student_views']==10206000,'Actual original REPL execution differs')
    return c


SEED=2026092701
RECIPE='3ff8f4b7e85b5608f5b45350aa18081499a7ef1d'
RXS=(1,3,4,6,8)
DAYS=(1,2,3)
OLD=('14-10','14-7','20-15','20-19','6-15','8-20')
STEPS=840
def ground_context(project):
    # Only the original Phase1 runtime and F0 source metadata are needed.
    phase=project/'releases'/(SOURCE_RUN+'-release')
    parent=read(phase/'runtime.json')
    require(parent['run_id']==SOURCE_RUN and parent['code_commit']==RECIPE,'Unverified PAMF ancestry')
    source=project/'runs'/SOURCE_RUN/'F'/f'main_split-repl-shuffled_time-3view-s{SEED}'/'source'
    files=project/'runs'/'20261023-phase1-practical-residual-full2x2-m600-r01'/'data/source/F0'
    contract=project/'runs'/'20261021-phase1-CRIC-DURA-comparison-m153-r02'/'data/F0/source_contract.json'
    definition=Path('configs/pamf_ssl_trisigtime.json')
    rt=dict(phase1_release=str(phase),frozen_sources=parent['frozen_sources'],source_contract=str(contract),
            PAMF_definition=str(definition),PAMF_sources={str(SEED):str(source)})
    c=read(contract)
    require(c==read(files/'source_contract.json'),'F0 source role mismatch')
    check_contract(c)
    return rt,c,files


def check_contract(c):
    require(c['schema']=='core90_game_source_roles_v1' and tuple(c['classes'])==OLD
            and tuple(c['source_rxs'])==RXS and tuple(c['source_days'])==DAYS
            and c['checkpoint_init']=='scratch_only' and c['target_access_before_freeze'] is False
            and c['counts']=={'L_s':6300,'U_s':56700,'V':27000},'Wrong ground contract')
    # Role IDs only. Never open an unlabeled TX field.
    ids=c['role_ids']
    require(set(ids)==set(c['counts']) and all(len(ids[k])==count for k,count in c['counts'].items())
            and len(set().union(*(set(group) for group in ids.values())))==90000,'Physical roles overlap')


def source_rows(files,c,role):
    require(role in ('L_s','V'),'No other training or evaluation role')
    ids=c['role_ids'][role]
    with np.load(files/(role+'_index.npz'),allow_pickle=False) as index, \
         np.load(files/(role+'_metadata.npz'),allow_pickle=False) as meta:
        require(index['ids'].tolist()==ids==meta['ids'].tolist(),'F0 physical order mismatch')
        rx,day,y=(meta[k] for k in ('rx_i','day_i','y'))
    x=np.load(files/(role+'_x.npy'),allow_pickle=False,mmap_mode='r')
    require(x.shape==(len(ids),2,256),'Expected original center-256 ground source')
    order=np.stack([np.flatnonzero((rx==r)&(day==d)&(y==t)) for r in RXS for d in DAYS for t in range(6)])
    require(order.size==len(ids) and len(np.unique(order))==len(ids),'Wrong ground labels')
    return x,order.reshape(15,6,-1),rx,day



def frozen(rt,c,device,seed=SEED,*,training_runtime=False):
    import experiments
    local=Path(__file__).resolve().parents[2]
    phase=Path(rt['phase1_release'])
    experiments.__path__=[str(local/'experiments'),str(phase/'experiments')]
    from experiments.pamf_repl_view_shuffle.runner import activate
    activate(rt)
    # activate() puts the original hooked BASE trainer before the unmodified
    # fallback supplied in the inference release. Preserve this order for E50 tails.
    if not training_runtime:
        experiments.__path__=[str(local/'experiments'),str(phase/'experiments')]+list(experiments.__path__)
        sys.path[:0]=[str(local),str(local/'code')]
    from experiments.pamf_repl_view_shuffle.source import load_reader
    folder=Path(rt['PAMF_sources'][str(seed)])
    cfg=validate_done(read(folder/'complete.json'),read(rt['PAMF_definition']),seed,c)
    require(cfg['code_commit']==RECIPE,'Wrong E50 code')
    reader,_=load_reader(str(folder),c,device)
    require(sum(p.numel() for p in reader.parameters())==232993 and len(reader.sequence_pool.views)==3
            and all(v.window_order.tolist()==ORDER for v in reader.sequence_pool.views),'Wrong original network')
    return reader.eval().requires_grad_(False)


def simulate(x,indices,rx,day,ids,scene,*,training_seed=None):
    from leo_practical.channel import Config,receiver_for_session,stable_seed,normalize_input
    from leo_practical.residual import ResidualChannel
    cfg=Config(fs_hz=25e6,fc_hz=2462e6,scenario=scene,processing_route='residual',
               mode='post_sync',equalization_enabled=False,reference_snr_db=30.,boundary='reflect')
    receiver_seed,noise_seed,role=(20261016423,2026122901,'source-V') if training_seed is None else (
        training_seed,training_seed,'source-L')
    values=[]
    for i in indices:
        hw=receiver_for_session(cfg,receiver_seed,f'rx{rx[i]}:day{day[i]}:eq1')
        z,_=normalize_input(x[i,0].astype(float)+1j*x[i,1].astype(float))
        y,_=ResidualChannel(cfg,stable_seed(noise_seed,role,scene,ids[i]),hw).process(z)
        values.append(np.stack([y.real,y.imag]))
    return np.array(values,dtype=np.float32)
