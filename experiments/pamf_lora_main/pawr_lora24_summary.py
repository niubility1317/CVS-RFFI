"""Compile the paired LoRa direct and restored readouts. Unit of replication is the frozen F seed."""
import csv
from pathlib import Path
from statistics import mean, stdev

from .pawr_lora24 import RUN, STAR, PAM, SAT, SEEDS, VIEWS, direct, read

NAMES = dict(riei='RIEI + PL', drift='DRIFT + PL', ibrff='IB-RFF + PL', sdg='SDG + PL',
             author='Receiver-agnostic RFFI + PL', star='STAR', pamf='PAMF 无星地增强', sat='PAMF 星地增强')
SCENES = ['Clean','郊区高','郊区中','郊区低','城市高','城市中','城市低','六景平均']


def panel(base, method, seed):
    origin = dict(star=STAR,pamf=PAM,sat=SAT).get(method,direct.RUN)
    alias = dict(star='star_b',pamf='pamf',sat='pamf',author='pl').get(method,method)
    before = read(base/origin/'readout'/f'scores-{alias}-{seed}.json')
    after = read(base/RUN/'readout'/f'scores-{method}-{seed}.json')
    if after['run_id'] != RUN or after['method'] != method:
        raise ValueError('Wrong restored run')
    rows = []
    for result in (before,after):
        if result['seed'] != seed or not result['truth_last'] or set(result['views']) != set(VIEWS):
            raise ValueError('Pair mismatch')
        for v in VIEWS:
            r = result['views'][v]
            if r['n'] != 30000 or abs(r['accuracy']*30000-r['correct'])>1e-6:
                raise ValueError('Packet count mismatch')
        rows.append([[100*result['views'][v][metric] for v in VIEWS] for metric in ('accuracy','macro_f1')])
    for item in rows:
        for scores in item:
            scores.append(mean(scores[1:]))
    return rows


def aggregate(base, dest):
    dest.mkdir(exist_ok=True,parents=True)
    detail, averages, table = [],[],[]
    for key,label in NAMES.items():
        pairs = [panel(base,key,s) for s in SEEDS]
        record = {}
        for i,scene in enumerate(SCENES):
            for k,metric in enumerate(('Accuracy','Macro-F1')):
                a = [p[0][k][i] for p in pairs]
                b = [p[1][k][i] for p in pairs]
                delta = [y-x for x,y in zip(a,b)]
                for seed,x,y,d in zip(SEEDS,a,b,delta):
                    detail.append([label,seed,scene,metric,x,y,d])
                line = [mean(a),stdev(a),mean(b),stdev(b),mean(delta),stdev(delta)]
                averages.append([label,scene,metric,*line])
                record[i,k] = line
        def fmt(i,k,p):
            a,sd,b,sd2,d,d_sd = record[i,k]
            return [f'{a:.2f} ± {sd:.2f}',f'{b:.2f} ± {sd2:.2f}',f'{d:+.4f}' if abs(d)>=.00005 else '0.0000'][p]
        table.append('| '+' | '.join([label]+[fmt(i,k,p) for i,k in [(0,0),(7,0),(7,1)] for p in range(3)])+' |')
    for name,header,rows in [
        ('paired_seeds',['方法','识别器种子','场景','指标','直通 (%)','PAWR (%)','差值 (pp)'],detail),
        ('paired_summary',['方法','场景','指标','直通均值 (%)','直通标准差','PAWR 均值 (%)','PAWR 标准差',
                           '配对差均值 (pp)','配对差标准差'],averages)]:
        with (dest/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
    result = ['## 配对测试结果','',
              '七景均接入同一恢复前端。每景 30,000 包，先按识别器种子求六景等权均值，再求三种子均值与样本标准差。差值为恢复后减去直通，单位为百分点。','',
              '| 方法 | Clean 直通 | Clean 恢复 | 差值 | 六景直通 | 六景恢复 | 差值 | 六景 F1 直通 | 六景 F1 恢复 | 差值 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',*table,'',
              '六景 F1 为逐景计算的十类 Macro-F1 的算术平均。详见 [分场景汇总](paired_summary.csv) 和 [逐种子配对](paired_seeds.csv)。','']
    (dest/'results.md').write_text(chr(10).join(result),encoding='utf8')
    print(chr(10).join(table))


if __name__=='__main__':
    import sys
    aggregate(Path(sys.argv[1]),Path(sys.argv[2]))
