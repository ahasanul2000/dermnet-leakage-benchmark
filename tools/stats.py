"""Statistical comparison of a reference model against others, from out-of-fold predictions.

usage: python tools/stats.py <results dirs...> --ref <name> [--metric macro_f1] [--boot 2000] [--out stats.md]

Model name = oof file tag without the _f<k>[_r<r>] or _r<r>_f<k> suffix, e.g. oof_swint_r1_f0.csv -> swint.

Tests (DermHiera proposal, Section 9):
  1. Corrected resampled t-test (Nadeau & Bengio 2003) on fold-wise metric differences
     var = (1/J + n_test/n_train) * s^2, df = J - 1  (J = folds x repeats)
  2. McNemar's exact test on pooled out-of-fold correctness (repeat 0)
  3. Paired, class-stratified bootstrap 95% CI of the pooled macro-F1 / balanced-accuracy difference
  4. Holm correction across all comparisons of each test family
"""
import argparse, glob, os, re
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, f1_score

METRICS = {
    'macro_f1': lambda y, p: f1_score(y, p, average='macro'),
    'balanced_accuracy': balanced_accuracy_score,
    'accuracy': lambda y, p: float(np.mean(y == p)),
}


def load_oof(dirs):
    """-> {model: {(repeat, fold): DataFrame[file,label,pred]}}"""
    out = defaultdict(dict)
    for d in dirs:
        for f in glob.glob(os.path.join(d, 'oof_*.csv')):
            tag = os.path.basename(f)[4:-4]
            m = re.match(r'(.+)_r(\d+)_f(\d+)$', tag)  # name_r<r>_f<k>
            if m:
                name, rep, fold = m.group(1), int(m.group(2)), int(m.group(3))
            else:
                m = re.match(r'(.+)_f(\d+)(?:_r(\d+))?$', tag)  # name_f<k>[_r<r>]
                if not m:
                    continue
                name, fold, rep = m.group(1), int(m.group(2)), int(m.group(3) or 0)
            if (rep, fold) in out[name]:
                raise SystemExit(f'duplicate run {name} r{rep} f{fold}: {f}')
            out[name][(rep, fold)] = pd.read_csv(f, usecols=['file', 'label', 'pred'])
    return out


def nadeau_bengio(diffs, n_train, n_test):
    d = np.asarray(diffs, float); J = len(d)
    if J < 2:
        return np.nan, np.nan
    var = (1 / J + n_test / n_train) * d.var(ddof=1)
    if var == 0:
        return np.inf * np.sign(d.mean()), 0.0 if d.mean() != 0 else 1.0
    t = d.mean() / np.sqrt(var)
    return t, 2 * stats.t.sf(abs(t), J - 1)


def mcnemar(ok_a, ok_b):
    b = int(np.sum(ok_a & ~ok_b)); c = int(np.sum(~ok_a & ok_b))
    p = stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p


def bootstrap_diff(y, pa, pb, fn, n_boot, rng):
    by = [np.where(y == c)[0] for c in np.unique(y)]
    obs = fn(y, pa) - fn(y, pb)
    D = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([rng.choice(ix, len(ix), replace=True) for ix in by])
        D[i] = fn(y[idx], pa[idx]) - fn(y[idx], pb[idx])
    return obs, np.percentile(D, 2.5), np.percentile(D, 97.5)


def holm(p):
    p = np.asarray(p, float); n = len(p); order = np.argsort(p)
    adj = np.empty(n); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (n - r) * p[i])); adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--ref', required=True)
    ap.add_argument('--metric', default='macro_f1', choices=list(METRICS))
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    oof = load_oof(a.dirs)
    if a.ref not in oof:
        raise SystemExit(f'reference {a.ref!r} not found; have {sorted(oof)}')
    fn = METRICS[a.metric]
    ref = oof[a.ref]
    rows = []
    for name, runs in sorted(oof.items()):
        if name == a.ref:
            continue
        keys = sorted(set(ref) & set(runs))
        if not keys:
            continue
        diffs, n_te = [], []
        for k in keys:
            A, B = ref[k], runs[k]
            assert (A.file.values == B.file.values).all(), f'{name} {k}: different test files/order'
            diffs.append(fn(A.label.values, A.pred.values) - fn(B.label.values, B.pred.values))
            n_te.append(len(A))
        n_total = int(np.mean(n_te)) * len({f for _, f in keys}) if keys else 0
        n_test = np.mean(n_te); n_train = n_total - n_test
        t, p_nb = nadeau_bengio(diffs, n_train, n_test)
        k0 = [k for k in keys if k[0] == 0]
        A = pd.concat([ref[k] for k in k0]); B = pd.concat([runs[k] for k in k0])
        y = A.label.values
        b, c, p_mc = mcnemar(A.pred.values == y, B.pred.values == y)
        obs, lo, hi = bootstrap_diff(y, A.pred.values, B.pred.values, fn, a.boot, rng)
        rows.append({'vs': name, 'runs': len(keys), f'mean_diff_{a.metric}': np.mean(diffs),
                     'nb_t': t, 'nb_p': p_nb, 'mcnemar_ref_only': b, 'mcnemar_other_only': c, 'mcnemar_p': p_mc,
                     f'pooled_diff_{a.metric}': obs, 'boot_ci_lo': lo, 'boot_ci_hi': hi})
    df = pd.DataFrame(rows)
    if len(df):
        df['nb_p_holm'] = holm(df.nb_p.fillna(1).values)
        df['mcnemar_p_holm'] = holm(df.mcnemar_p.values)
        df['boot_ci_excludes_0'] = (df.boot_ci_lo > 0) | (df.boot_ci_hi < 0)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(f'reference: {a.ref}   metric: {a.metric}   (positive diff = reference better)\n')
    print(df.round(4).to_string(index=False))
    if a.out:
        with open(a.out, 'w') as f:
            f.write(df.round(4).to_markdown(index=False) if hasattr(df, 'to_markdown') else df.to_csv(index=False))


if __name__ == '__main__':
    main()
