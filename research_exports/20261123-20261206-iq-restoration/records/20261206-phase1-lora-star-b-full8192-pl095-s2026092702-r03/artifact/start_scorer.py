from pathlib import Path
import json,os,subprocess,sys
root=Path(__file__).parent
repo=Path("n607-project:/lora-pamf-tri-tuning/standard_ce_baselines_20261010")
dataset=Path('G:/SAVE/数据集/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers')
if not (root/'release/submit.json').is_file() or not (dataset/'multiple_receiver_test.zip').is_file(): raise FileNotFoundError('Missing submitted run or truth archive')
os.environ['PATH']=os.pathsep.join(['C:/Program Files/Git/cmd','C:/Program Files/Git/usr/bin','C:/Windows/System32','C:/Windows',os.environ.get('PATH','')])
os.environ.setdefault('USERPROFILE','<host-home>')
os.environ.setdefault('USERNAME','lh594')
os.environ.setdefault('PATHEXT','.COM;.EXE;.BAT;.CMD')
marker=root/'scorer_process.json'
if marker.exists(): raise FileExistsError('scorer already registered')
argv=[sys.executable]+["-u","-m","experiments.pamf_lora_main.native_iq_star_b_pl095_lowmem_delivery","watch-score","--submit","project:/local_artifacts/20261206-phase1-lora-star-b-full8192-pl095-s2026092702-r03/release/submit.json","--ssh-config","project:/tools/n607_ssh_config","--dataset","G:/SAVE/数据集/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers","--output","project:/local_artifacts/20261206-phase1-lora-star-b-full8192-pl095-s2026092702-r03/readout","--method","star_b"]
with (root/'scorer.log').open('x',encoding='utf-8') as log:
    proc=subprocess.Popen(argv,cwd=repo,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS,close_fds=True)
with marker.open('x',encoding='utf-8') as f:
    json.dump({'pid':proc.pid,'argv':argv,'cwd':str(repo)},f,ensure_ascii=False,indent=2);f.write('\n')
print(proc.pid)
