"""Contrasts within the predeclared matrices. Descriptive differences from fixed summaries."""
from statistics import mean

KEYS=('clean','six','A','R','H','auc','oscr','mean_H','mean_R','mean_A','transition','future_R','permanent_R')
R108={'tone':(306,116,110),'stable':(122,118,112),'blend':(124,120,114)}


def contrasts():
    for generator,ids in R108.items():
        yield 'R108',generator,'B100-B0',[(ids[2],ids[0])]
        yield 'R108',generator,'B50-B0',[(ids[1],ids[0])]
    for index,lab in ((1,'B50-B0'),(2,'B100-B0')):
        yield 'R108','average',lab,[(v[index],v[0]) for v in R108.values()]
    for k in ['stable','blend']:
        yield 'R108','average',k+'-tone',list(zip(R108[k],R108['tone']))
    yield 'R108','average','open1pct-native',[(i+1,i) for i in [306,*range(110,126,2)]]
    for origin,methods in [(130,('exchange','teacher','field-spread')),
                           (144,('Match-First','field-tone','quarter-sixteenth'))]:
        for factor,name in enumerate(methods):
            bit=1<<factor
            yield ('R128' if origin==130 else 'R142'),'average',name,[(origin+v,origin+v-bit)for v in range(8)if v&bit]
    for bit, factor in ((1,'Band-Flip'),(2,'field-tone'),(4,'sixteen-four')):
        yield 'R152','average',factor,[(154+v,154+v-bit)for v in range(8)if v&bit]
    for start, policy in ((154,'Flip4-Match'),(155,'Band4-Match')):
        yield 'R152','average',policy,[(start,145),(start+2,147)]
    yield 'R138','pOwn54 nomination','brepel-pOwn54 verification',[(138,306)]
    yield 'R138','brepel nomination','brepel-pOwn54 verification',[(102,139)]
    yield 'R138','brepel verification','pOwn54-brepel nomination',[(138,102)]
    yield 'R138','pOwn54 verification','pOwn54-brepel nomination',[(306,139)]


def calculate(stats,complete=True):
    output=[]
    for arm in ('R148','R120'):
        ref={v['run']:v for v in stats if v['arm']==arm}
        for study,context,factor,pairs in contrasts():
            if any(a not in ref or b not in ref for a,b in pairs):
                assert not complete
                continue
            effects=[{k:ref[a][k]-ref[b][k] for k in KEYS} for a,b in pairs]
            row=dict(arm=arm,study=study,context=context,factor=factor,pair_count=len(pairs),
                     comparisons=' '.join(f'{a}-{b}'for a,b in pairs))
            for k in KEYS:
                row['delta_'+k]=mean(d[k]for d in effects)
                row['positive_'+k]=sum(d[k]>1.e-7 for d in effects)
            output.append(row)
    return output
