"""Select on source only, then evaluate one restored model in fresh processes."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from .launch import CFG,CONFIG,ROOT,RUN,QUEUE,read,write,require
from .rffi_dispatch import run_row
from .cpar_repair import ARMS,choose

MODULE='experiments.osr.cpar_repair'


def main():
    require(CONFIG=='configs/cpar_repair.json' and Path.cwd().name==RUN+'-release' and
            ROOT.is_dir() and not QUEUE.exists() and tuple(CFG['methods'])==ARMS,'Wrong fresh root')
    os.environ['RFFI_EXPERIMENT_CONFIG']=CONFIG
    write(ROOT/'started.json',dict(pid=os.getpid(),cwd=str(Path.cwd()),run=RUN))
    with ThreadPoolExecutor(max_workers=len(ARMS)) as pool:
        tasks=[pool.submit(run_row,r,i%2,MODULE,True) for i,r in enumerate(ARMS)]
        for future in tasks:
            future.result()
    choice=choose({a:read(ROOT/a/'source.json')['history'] for a in ARMS},CFG['cpar'])
    if choice is None:
        write(ROOT/'status.json',dict(complete=False,source_only=True,reason='no eligible model'))
        print('GROUND_FAILED_NO_TARGET',flush=True)
        return
    write(ROOT/'choice.json',choice)
    print('SOURCE_CHOICE',choice['arm'],choice['record']['step'],flush=True)
    run_row('cpar',0,MODULE)
    write(ROOT/'status.json',dict(complete=True,selected=choice['arm'],steps=choice['record']['step']))
    print('MATRIX_COMPLETE',RUN,flush=True)


if __name__=='__main__':
    main()
