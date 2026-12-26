"""Run independent aggregate-only reports on an already scored WiSig development run."""
import argparse
import csv
import io
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter


REPORTS = {
    'dual': ('osr_conflict_bound', 16),
    'scene_bound': ('osr_scene_bound', 12),
    'fixed_auc': ('osr_enrollment_auc', 128),
    'deletion': ('osr_scene_deletion', 140),
    'gallery_auc': ('osr_gallery_auc', 96),
    'dependence': ('osr_impostor_dependence', 32),
    'conflicts': ('osr_dominance', 104),
}


def code(name):
    folder = Path(__file__).parent
    source = (folder/(REPORTS[name][0]+'.py')).read_text('utf8')
    if name in ('dual', 'scene_bound'):
        common = (folder/'osr_dominance.py').read_text('utf8').split('def main():')[0]
        source = common + ''.join(line for line in source.splitlines(True)
                                  if not line.startswith('from tools.osr_dominance import'))
    return source.encode('utf8')


def main(workspace, release, config, destination):
    import shlex
    start = perf_counter()
    cmd = (f'cd {shlex.quote(release)} && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 '
           f'MKL_NUM_THREADS=1 PYTHONPATH=.:code ~/.conda/envs/CVS-RFFI/bin/python - {shlex.quote(config)}')

    def task(name):
        path = destination/(name+'.csv')
        t0 = perf_counter()
        if not path.exists():
            proc = subprocess.run(['ssh', '-T', '-F', str(workspace/'tools/n607_ssh_config'),
                                   '-o', 'BatchMode=yes', 'N607', cmd],
                                  input=code(name), stdout=subprocess.PIPE, check=True)
            content = proc.stdout
        else:
            content = path.read_bytes()
        rows = list(csv.DictReader(io.StringIO(content.decode('utf-8-sig'))))
        if len(rows) != REPORTS[name][1]:
            raise ValueError(f'Incomplete table: {name}, {len(rows)}')
        if not path.exists():
            with path.open('xb') as stream:
                stream.write(content)
        print(name, len(rows), round(perf_counter()-t0, 2), flush=True)
        return rows

    with ThreadPoolExecutor(max_workers=3) as executor:
        data = dict(zip(REPORTS, executor.map(task, REPORTS), strict=True))
    for row in data['dependence']:
        if row['n'] == '26':
            g = next(x for x in data['gallery_auc'] if x['gallery']=='26'
                     and x['cohort']==row['population'] and x['matcher']==row['matcher'])
            assert abs(float(row['observed']) - float(g['true_vs_max'])) < 1e-10
    old = destination.parents[1]/(destination.parent.name[:-2]+'34')/'results/dominance.csv'
    with old.open(encoding='utf-8-sig') as stream:
        counts = {(x['path'], x['n']): x for x in csv.DictReader(stream) if x['family']=='all_score'}
    for row in data['conflicts']:
        ref = counts[row['path'], row['n']]
        assert row['before'] == ref['edges'] and int(row['forced_unknown']) <= int(ref['forced_unknown'])
        if row['extra']=='peak_event':
            assert row['reversed']=='0'
    print('elapsed', round(perf_counter()-start, 2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('workspace', type=Path)
    parser.add_argument('release')
    parser.add_argument('config')
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    main(**vars(args))
