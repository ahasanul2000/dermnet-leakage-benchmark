"""Summarise results.

python tools/collect.py tune results/tune results/tune-dh   -> best lr per model (inner-val only), timing
python tools/collect.py cv   results/cv-*                   -> mean +- sd per model over folds
"""
import glob, json, os, re, sys
from collections import defaultdict

import numpy as np


def load(dirs):
    R = []
    for d in dirs:
        for f in glob.glob(os.path.join(d, 'result_*.json')):
            r = json.load(open(f)); r['_file'] = f; R.append(r)
    return R


def tune(dirs):
    by = defaultdict(list)
    for r in load(dirs):
        j = r['job']
        by[j['model']].append((j['lr'], r['best_val_macro_f1'], r['train_minutes'], r['epochs_run'],
                               np.median([h['img_per_s'] for h in r['history']])))
    best = {}
    print(f'{"model":40s} {"lr":>8s} {"val mF1":>8s} {"min":>6s} {"img/s":>6s}')
    for mname, rows in sorted(by.items()):
        rows.sort()
        b = max(rows, key=lambda x: x[1])
        best[mname] = b[0]
        for lr, f1, mins, ep, ips in rows:
            print(f'{mname:40s} {lr:8.1e} {f1:8.4f} {mins:6.1f} {ips:6.0f} {"<- best" if lr == b[0] else ""}')
    json.dump(best, open('configs/best_lr.json', 'w'), indent=1)
    print('\nwrote configs/best_lr.json')


def cv(dirs):
    keys = ['accuracy', 'balanced_accuracy', 'macro_f1', 'weighted_f1', 'mcc', 'macro_auc_ovr', 'macro_specificity']
    by = defaultdict(dict)
    for r in load(dirs):
        if 'macro_f1' not in r:  # tuning runs have no test metrics
            continue
        j = r['job']
        name = re.sub(r'_f\d+(_r\d+)?$', '', j['tag'])
        by[name][(j.get('repeat', 0), j['fold'])] = r
    print(f'{"model":28s} {"n":>3s} ' + ' '.join(f'{k[:10]:>14s}' for k in keys))
    rows = []
    for name, d in by.items():
        vals = {k: np.array([r[k] for r in d.values()]) for k in keys}
        rows.append((vals['macro_f1'].mean(), name, len(d), vals))
    for _, name, n, vals in sorted(rows, reverse=True):
        print(f'{name:28s} {n:3d} ' + ' '.join(f'{vals[k].mean():7.4f}±{vals[k].std(ddof=1) if n > 1 else 0:.4f}' for k in keys))


if __name__ == '__main__':
    {'tune': tune, 'cv': cv}[sys.argv[1]](sys.argv[2:])
