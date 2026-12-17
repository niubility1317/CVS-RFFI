"""One-time removal of retired experiment payloads. Run plan, apply and verify separately."""
from collections import Counter
from pathlib import Path
import concurrent.futures
import json
import os
import re
import sys
from n607_retire_20261217 import ROOT, check, idle, info
from n607_deep_20261217 import OUT, save

CACHE = '20261023-phase1-external-DURA-IQ-cache-m34-r01'
EXT = {'20261019-phase1-external-dg-concat-pl-m219-r03',
       '20261021-phase1-dg-sourcecount1to6-m432-r01'}
READOUT = '20261023-phase1-external-DURA-readouts-m492-r01'
VIEWS = ['clean', 'practical_high', 'practical_mid', 'practical_low_suburban',
         'practical_high_urban', 'practical_mid_urban', 'practical_low_urban']
PROTECTED = ('-unrolled-selfsup-', '-R65-', '-stage2-graph-', '-r17-IQ-joint-compact-',
             '-R44-pruned-refine-', '-R46-delayed-prune-', '-R38-compression-methods-',
             '-RXcanonical-', '-repeatViews-', '-cleanTangent-', '-IQenhance-', '-SIGdeepMLP-',
             '-SIGfullRateContext-', '-SIGfullRatePlain-', 'F-ablation-m63-r01')
OLD = {'best_val_model_test_overall.pth', 'best_val_model_test_seen_day_unseen_rx.pth',
       'best_val_model_test_unseen_day_seen_rx.pth', 'best_test_overall_model.pth',
       'best_seen_day_unseen_rx_model.pth', 'best_unseen_day_seen_rx_model.pth'}
SWEEP = {'a1_mechanism_periodic_s392005_20260910_r1',
         '20260920-phase1-daot-rc4-residual-ratios-manysig-s392005-r01',
         '20260918-phase1-daot-rc4-practical4-manysig-s392005-r03',
         '20260918-phase1-daot-rc4-original-leo-manysig-s392005-r01'}


def meta(p):
    return json.loads(p.read_bytes()) if p.is_file() else {}


def present(paths):
    return all(p.is_file() and p.stat().st_size > 0 for p in paths)


def candidate(key):
    # Input list contains inventory paths only. Recheck roles and retained counterparts on N607.
    r = Path(key)
    check(not r.is_absolute() and '..' not in r.parts and r.parts[0] == 'runs', r)
    run = r.parts[1]
    d = ROOT / r
    check(d.resolve() == d and d.is_relative_to(ROOT), d)
    if any(protected in run for protected in PROTECTED):
        return
    if run.startswith(('20261019-phase1-restoration-', '20261020-phase1-restoration-',
                       '20261021-phase1-restoration-', '20261031-phase1-DURA-')):
        if d.name == 'prediction' and d.parent.parent.name == 'target_confirmation':
            arm = d.parents[2]
            suffix = '.restored.iq.npy'
            extra = '.restored.features.npy'
            retained = [d.parent / 'summary.json', d / 'physical_ids.npy',
                        *[d / (v + '.restored.logits.npy') for v in VIEWS]]
            if d.parent.name != 'backfill_restorer':
                retained.append(arm / d.parent.name / 'final.pt')
        elif d.name == 'target_prediction':
            arm = d.parent
            suffix, extra = '.iq.npy', None
            retained = [arm / 'target_summary.json', arm / 'final.pt', d / 'physical_ids.npy',
                        *[d / (v + '.logits.npy') for v in VIEWS]]
        elif d.name == 'prediction' and d.parent.name == 'target':
            arm = d.parents[1]
            suffix, extra = '_refined_iq.npy', None
            retained = [d.parent / 'summary.json', arm / 'final.pt', *[d / (v + '.npz') for v in VIEWS]]
        else:
            return
        m = meta(d / 'complete.json')
        if (m.get('status') == 'PREDICTIONS_COMPLETE' and m.get('count') == 168000
                and set(m.get('views', [])) == set(VIEWS) and present(retained)
                and meta(arm / 'complete.json').get('status') == 'ANALYZED'):
            files = [d / (v + suffix) for v in VIEWS]
            if not present(files):
                return
            out = [('restored_iq', p) for p in files]
            if extra:
                out.extend(('intermediate_features', d / (v + extra)) for v in VIEWS
                           if (d / (v + extra)).is_file())
            return out
    elif run == CACHE and len(r.parts) == 4:
        m = meta(d.parent / 'complete.json')
        if (m.get('status') == 'DURA_IQ_CACHE_COMPLETE' and m['run_id'] == CACHE
                and d.name in m['tests'] and set(m['views']) == set(VIEWS)
                and present([Path(m['G']['checkpoint']), d / 'index.npz'])):
            paths = [d / (v + '.npy') for v in VIEWS]
            if present(paths):
                return [('external_iq_cache', p) for p in paths]
    elif run in EXT | {READOUT} and len(r.parts) == 3:
        scores = d / 'scores'
        m = meta(scores / 'complete.json')
        if (m.get('status') != 'SCORED_COMPLETE' or m.get('row_id') != d.name
                or not present([scores / 'scores.json'])):
            return
        pred = d / ('predictions' if run == READOUT else 'prediction')
        files = [pred / test / 'predictions.npz' for test in m['tests']]
        if not files or not present(files):
            return
        result = [('superseded_external_predictions', p) for p in files]
        if run in EXT:
            trained = meta(d / 'complete.json')
            if (trained.get('status') != 'ANALYZED' or not trained.get('satellite_train_augmentation')
                    or not trained.get('trained') or not (d / 'source/freeze.json').is_file()):
                return
            for stage in ['stage1', 'stage2']:
                for name in ['last.pt', 'best.pt']:
                    p = d / 'source' / stage / name
                    if p.is_file():
                        result.append(('superseded_external_weights', p))
        return result
    elif (run.startswith(('202610', '202611')) and r.parts[-2] == 'source'
          and d.name in {'segment20', 'segment30', 'segment50'}):
        if (present([d / 'initial_smoke.pt', d / 'final_ssdg.pth', d.parent / 'final_ssdg.pth'])
                and meta(d / 'smoke.json').get('status') == 'PASS'
                and meta(d / 'complete.json').get('status') == 'SOURCE_FROZEN'
                and meta(d.parent / 'complete.json').get('status') == 'SOURCE_FROZEN'):
            return [('initial_smoke_weights', d / 'initial_smoke.pt')]
    elif (len(r.parts) == 3 and re.search('20260[56][0-3][0-9]', run)
          and present([d / 'best_val_model.pth', d / 'best_primary_ood_model.pth'])):
        return [('old_test_snapshots', d / n) for n in sorted(OLD) if (d / n).is_file()]
    elif run in SWEEP and len(r.parts) == 5 and d.parent.name == 'target_epochs':
        # Retain the final epoch, metadata, score and checkpoint for every evaluation.
        if (re.fullmatch('E[01][0-9]{2}', d.name) and present([d / 'score.json',
                d / 'predictions.json', d.parent / 'E200/score.json', d.parent / 'E200/predictions.json'])):
            return [('historical_epoch_predictions', d / 'predictions.json')]
    elif (re.fullmatch(r'phase1_adv3b02_multiview_keepold_rx(20_1|3_19|7_14|7_7|8_8)_u(1|10)_20260702', run)
          and len(r.parts) == 3 and re.fullmatch('LEO(IQ28|MODEL29|FEAT30|FEAT31)_[A-Z0-9_]+', d.name)
          and 'IDENTITY' not in d.name):
        files = [d / ('features_' + k + '_repaired.npz') for k in ['clean', 'leo']]
        if present(files + [d.parent / 'summary_phase1_multiview_keepold.csv']):
            return [('retired_adapter_features', p) for p in files]


def probe(key):
    try:
        results = candidate(key)
        if not results:
            return [key, [], 'not_matched']
        files = [[kind, str(p.relative_to(ROOT)), info(p)] for kind, p in results]
        return [key, files, 'ok']
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        return [key, [], repr(exc)]


def main(batch, action):
    check(batch in ['history', 'smoke'], batch)
    dest = OUT / (batch + '.json')
    event = OUT / (batch + '.events')
    if action == 'plan':
        keys = json.loads((OUT / (batch + '.inputs')).read_bytes())
        with concurrent.futures.ThreadPoolExecutor(6) as pool:
            rows = list(pool.map(probe, sorted(set(keys))))
        items = [entry for key, files, reason in rows for entry in files]
        check(len(items) == len({item[1] for item in items}), 'duplicate file')
        save(dest, items)
        save(OUT / (batch + '.skipped'), [[key, why] for key, files, why in rows if not files])
        print(len(items), Counter(kind for kind, _, _ in items), sum(s[4] for _, _, s in items))
        return
    items = json.loads(dest.read_bytes())
    if action == 'verify':
        done = event.read_text().splitlines()
        check(done == [n for k, n, s in items], 'incomplete events')
        check(all(not os.path.lexists(n) for n in done), 'file remains')
        print('VERIFIED', batch, len(done), sum(s[4] for _, _, s in items))
        return
    check(action == 'apply', action)
    with event.open('x', buffering=1) as log:
        for start in range(0, len(items), 400):
            group = items[start:start+400]
            idle(set(Path(n).parts[1] for _, n, _ in group))
            for kind, n, before in group:
                p = ROOT / n
                check(p.is_relative_to(ROOT / 'runs') and '..' not in p.parts and info(p) == before, n)
                p.unlink()
                print(n, file=log)
    print('APPLIED', batch, len(items))


if __name__ == '__main__':
    check(Path.cwd() == ROOT == ROOT.resolve() and OUT.resolve() == OUT, ROOT)
    main(*sys.argv[1:])
