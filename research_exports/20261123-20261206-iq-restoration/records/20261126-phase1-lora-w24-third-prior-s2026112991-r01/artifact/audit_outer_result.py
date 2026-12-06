from pathlib import Path
import json
import sys

path = Path(sys.argv[1])
result = json.loads(path.read_text(encoding='utf-8'))
assert result['status']=='ANALYZED' and result['truth_last'] is True
assert result['n_physical']==30000 and result['n_six']==180000 and result['seeds']==[2026092702]
assert result['direct_clean_parity']=='exact'
out={}
for route,readouts in result['readouts'].items():
    assert list(readouts)[-1]=='outer_objective_half'
    counts={mode:arms['2026092702'] for mode,arms in readouts.items()}
    compare={}
    for name,rows in result['paired'][route].items():
        row=rows['2026092702']
        compare[name]={v:row[v] for v in ('six_scene','practical_low_urban','clean')}
        for measure,value in compare[name].items():
            assert value['repairs']-value['harms']==value['net'] and len(value['net_by_receiver'])==15
    activity=result['activity'][route]
    assert len(activity)==15*7 and all(v[-2:]==[2000,2000] for v in activity.values())
    out[route]=dict(counts=counts,paired=compare)
formal=out['full_native']['counts']['outer_objective_half']
criteria=dict(six=162000-formal['six_correct'],low=25500-formal['correct_by_scene']['practical_low_urban'],
              clean=28566-formal['correct_by_scene']['clean'])
print(json.dumps(dict(count_gaps=criteria,routes=out)))
