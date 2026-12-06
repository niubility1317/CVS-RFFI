"""Format independently scored, fixed fusion predictions; no data access."""
import argparse
import json
from pathlib import Path
import sys

TX = {'0': '14-10', '1': '14-7', '2': '20-15', '3': '20-19', '4': '6-15', '5': '8-20'}


def format_report(d):
    views = d['views']
    modes = ('direct', 'dura', 'real_gain', 'candidate')
    lines = ['## 独立评分结果', '',
             f"物理包数：{d['n_physical']}；七景预测完成后独立连接真值。历史 Full 测试及研发面板已有曝光。",
             '', '| 场景 | 输入直通 | DURA | 实增益 | 本融合 | 融合−较强主对照（百分点） |',
             '|---|---:|---:|---:|---:|---:|']
    for view in [*views, 'six_scene']:
        values = [d['readouts'][m]['six_accuracy'] if view == 'six_scene' else d['readouts'][m]['accuracy'][view] for m in modes]
        diff = 100 * (values[3] - max(values[1:3]))
        lines.append('| ' + ' | '.join([view, *(f'{v*100:.4f}%' for v in values), f'{diff:+.4f}']) + ' |')
    lines += ['', '数值验收：' + '、'.join(f'{k}={v}' for k,v in d['numeric_acceptance'].items()) + '。单场景及分组退化须结合下方明细单独判断。',
              '', '## 同包改对和改错', '',
              '置信区间为按接收机分层的物理包配对 bootstrap；六景把同一包的六个视图一起重采样。', '',
              '| 对照 | 场景 | 改对 | 改错 | 净变化 | 差值（百分点） | 95% 配对区间（百分点） |',
              '|---|---|---:|---:|---:|---:|---:|']
    for ref in modes[:-1]:
        for view in ('six_scene', *views):
            p=d['paired'][ref][view]
            lo,hi=p['ci95_difference_pp']
            lines.append(f"| {ref} | {view} | {p['repaired']} | {p['harmed']} | {p['net']:+d} | {p['difference_pp']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    lines += ['', '## 按接收机、发射机和日期分组', '', '数字为融合相对所列对照的准确率差，单位为百分点；六景为等权平均。']
    for field, groups in d['groups'].items():
        lines += ['', f'### {field}', '', '| 组 | 包数 | 六景−DURA | 低城区−DURA | clean−DURA | 六景−实增益 | 低城区−实增益 | clean−实增益 |', '|---|---:|---:|---:|---:|---:|---:|---:|']
        for name,item in groups.items():
            label = f'{name}（TX {TX[name]}）' if field == 'label' and name in TX else name
            n=item['n']; vals=[]
            for ref in ('dura','real_gain'):
                for view in ('six_scene','practical_low_urban','clean'):
                    vals.append(100*item['candidate_vs'][ref][view]['net']/(n*(6 if view=='six_scene' else 1)))
            lines.append('| ' + ' | '.join([label,str(n),*(f'{v:+.4f}' for v in vals)]) + ' |')
    if 'day' not in d['groups']:
        lines += ['', '本数据契约未提供可用日期分组。']
    lines += ['', '其余逐组、逐场景计数和配对结果见 scores.json；需要结合各场景差异判断明显退化。', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    p=argparse.ArgumentParser()
    p.add_argument('scores',type=Path)
    args=p.parse_args()
    print(format_report(json.loads(args.scores.read_text(encoding='utf-8'))))
