"""Read back the numeric deltas of the project's generated SCALR dashboards."""
import argparse
import csv
import json
from pathlib import Path
import subprocess


ROOT=Path(__file__).resolve().parents[1]
# Explicit identities independent of any presentation string substitution.
CASES=(
    ('CONTRAST','contrast','reconcile',(84,)),
    ('ALIGN','align','reconcile',(86,87)),
    ('NEIGHBOR','neighbor','align',(88,89)),
)


def differences(folder,method,ref,units):
    table={}
    with (folder/('units.csv' if units else 'summary.csv')).open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['arm'] not in (method,ref) or row['n']=='0':
                continue
            key=row['pool']+'/'+row['rx'] if units else 'panel'
            table.setdefault((row['n'],key),{})[row['arm']]=row
    out={}
    for (n,key),values in table.items():
        out.setdefault(n,{})[key]=[float(values[method][m])-float(values[ref][m])
                                  for m in ('old','new','H','loss')]
    return out


CHECK=r"""
function verify(){
  const numeric=html=>Array.from(html.matchAll(/<(?:span|td) class="(?:pos|neg|)">([^<]+)</g),
                               m=>Number(m[1].replace('−','-')));
  function check(tag,actual,expected){
    if(actual.length!==expected.length || actual.some((x,i)=>!Number.isFinite(x)||Math.abs(x-expected[i])>0.000501))
      throw Error(tag+' '+JSON.stringify({actual,expected}));
  }
  if(Object.keys(data).sort().join()!==Object.keys(reference).sort().join())throw Error('wrong panels');
  let count=0;
  for(const [tag,sheet] of Object.entries(reference)){
    for(const n of ['5','10','20']){
      ids.panel.value=tag;
      ids.n.value=n;
      draw();
      check(tag+'/'+n,numeric(ids.cards.innerHTML),sheet.cards[n].panel);
      const rows=ids.units.innerHTML.split('<tr>').slice(1);
      if(rows.length!==Object.keys(sheet.units[n]).length)throw Error('wrong receiver coverage');
      for(const [rx,values] of Object.entries(sheet.units[n])){
        const row=rows.find(x=>x.startsWith('<td>'+rx+'</td>'));
        check(tag+'/'+n+'/'+rx,numeric(row),values.slice(0,3));
        count++;
      }
    }
  }
  console.log(Object.keys(reference).join(','),count,'receiver-stage rows verified');
}
verify();
"""


def validate(node):
    for name,method,ref,numbers in CASES:
        html=(ROOT/'docs'/f'SCALR_{name}_20261227.html').read_text(encoding='utf8')
        # Only run our generated local page, using a minimal DOM for its draw function.
        script=html.split('<script>')[1].split('</script>')[0]
        expected={}
        for n in numbers:
            paths=list((ROOT/'automation_reports/CV-SincNet').glob(f'*-phase2-scalr-{method}-*-r{n}/results'))
            if n==89 and not paths and '"R89":' not in script:
                continue
            folder,=paths
            expected[f'R{n}']=dict(cards=differences(folder,method,ref,False),units=differences(folder,method,ref,True))
        start=next(iter(expected))
        header="const reference="+json.dumps(expected)+";\n"
        header+="const ids={recovery:{value:'0'},panel:{value:'"+start+"'},n:{value:'20'},cohort:{value:'all'}};\n"
        header+="const document={getElementById:id=>(ids[id]??={})};\n"
        subprocess.run([node,'-'],input=header+script+CHECK,encoding='utf8',check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--node',default='node')
    validate(parser.parse_args().node)
