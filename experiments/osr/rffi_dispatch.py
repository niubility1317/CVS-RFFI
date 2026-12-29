"""One shared queue and one serial truth-side process at a time."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
import time
from .launch import CFG,CONFIG,ROOT,RUN,PROJECT,QUEUE,SHARED,claim,status,devices,write,require

score_lock = Lock()


def run_row(row,preferred,module='experiments.osr.rffi_ground',source_only=False):
    cmd=[sys.executable,'-X','faulthandler','-u','-m']
    if row=='audit':
        p=subprocess.Popen(cmd+['experiments.osr.rffi_audit'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
        print('CPU_AUDIT',p.pid,flush=True)
        require(p.wait()==0,'Failed original paired diagnostic')
    else:
        gpu,uid=claim(row,preferred)
        try:
            p=subprocess.Popen(cmd+[module,row],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid,CUDA_DEVICE_ORDER='PCI_BUS_ID'))
            status(row,'RUNNING',gpu=gpu,pid=p.pid,uuid=uid)
            print('START',row,p.pid,gpu,flush=True)
            seen=False
            while p.poll() is None:
                if not seen:
                    _,apps=devices()
                    if (uid,p.pid) in apps:
                        proc=Path('/proc')/str(p.pid)
                        print('LIVE',row,p.pid,os.getpid(),gpu,apps[uid,p.pid],
                            (proc/'cwd').resolve(),(proc/'cmdline').read_bytes().split(bytes([0])),
                            (ROOT/'run.log').stat().st_size,flush=True)
                        seen=True
                time.sleep(2)
            require(p.returncode==0,'Prediction failed '+row+' '+str(p.returncode))
        finally:
            status(row,'IDLE')
    if source_only:
        require((ROOT/row/'source.json').exists(),'Missing source completion')
        return
    require((ROOT/row/'predicted.json').exists(),'Missing prediction completion')
    with score_lock:
        subprocess.run(cmd+['experiments.osr.rffi_full_score',row],
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
    require((ROOT/row/'complete.json').exists(),'Missing score')


if __name__=='__main__':
    require(CONFIG in ('configs/rffi_ground.json','configs/rffi_fixed5.json') and Path.cwd().name==RUN+'-release'
            and ROOT.is_dir() and not QUEUE.exists(),'Wrong fresh root')
    os.environ['RFFI_EXPERIMENT_CONFIG']=CONFIG
    audit=[] if CFG.get('fixed_support') else ['audit']
    write(ROOT/'started.json',dict(pid=os.getpid(),cwd=str(Path.cwd()),run=RUN))
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks=[pool.submit(run_row,r,i%2) for i,r in enumerate(CFG['methods']+audit)]
        for future in tasks:
            future.result()
    write(ROOT/'status.json',dict(complete=True,methods=CFG['methods'],matched_audit=bool(audit)))
    print('MATRIX_COMPLETE',RUN,flush=True)
