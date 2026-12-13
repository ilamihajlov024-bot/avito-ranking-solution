"""Reconstruct the RRF submission from saved full-train test predictions."""
import argparse
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from metrics import NDCGEvaluator

KEYS = ['search_id', 'item_id']

def load(path):
    df = pd.read_parquet(path)
    for key in KEYS:
        df[key] = df[key].astype(str)
    assert not df.duplicated(KEYS).any(), path
    assert np.isfinite(df['score']).all(), path
    return df

def align(base, part):
    idx = pd.MultiIndex.from_frame(base[KEYS])
    assert len(base) == len(part)
    values = part.set_index(KEYS)['score'].reindex(idx).to_numpy(dtype=np.float64)
    assert np.isfinite(values).all()
    return values

def zscore(df, col):
    g = df.groupby('search_id', sort=False)[col]
    return ((df[col] - g.transform('mean')) / g.transform('std', ddof=0).replace(0, np.nan)).fillna(0).to_numpy(dtype=np.float64)

def rank(df, col):
    return df.groupby('search_id', sort=False)[col].rank(pct=True, method='average').to_numpy(dtype=np.float64)

def rrf(df, col):
    r = df.groupby('search_id', sort=False)[col].rank(ascending=False, method='average').to_numpy(dtype=np.float64)
    return 1 / (5 + r)

def combine(root, split, variant):
    sub = 'oof' if split == 'val' else 'predictions'
    suffix = '.parquet' if split == 'val' else '_test.parquet'
    v7 = root / 'ranking_v7_results' / sub
    v10 = root / 'ranking_v10_results' / sub
    df = load(v7 / ('cb_pairwise_fold_purged_seed42' + suffix)).rename(columns={'score':'pw42'})
    seeds = ['pw42']
    for seed in [123, 777, 2026, 1337]:
        name = f'pw{seed}'
        df[name] = align(df, load(v10 / (f'pairwise_reference_fold_purged_seed{seed}' + suffix)))
        seeds.append(name)
    total = np.zeros(len(df), dtype=np.float64)
    for name in seeds:
        total += zscore(df, name)
    df['seed_mean_zscore'] = total / len(seeds)
    if variant == 'rrf':
        extra = 'graded_deep8_no_history'
        norm = rrf
    else:
        extra = 'pairwise_no_history'
        norm = rank
    df[extra] = align(df, load(v10 / (f'{extra}_fold_purged_seed42' + suffix)))
    df['score'] = 0.5 * norm(df, 'seed_mean_zscore') + 0.5 * norm(df, extra)
    return df

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path.cwd()/'ranking_project')
    p.add_argument('--variant', choices=['rrf','v12'], default='rrf')
    p.add_argument('--e53-test', type=Path, default=None)
    p.add_argument('--e53-weight', type=float, default=0.2)
    p.add_argument('--e53-method', choices=['rank','zscore'], default='rank')
    p.add_argument('--skip-validation', action='store_true')
    a = p.parse_args()
    assert 0 <= a.e53_weight <= 1
    if not a.skip_validation:
        val = combine(a.root, 'val', a.variant)
        ev = NDCGEvaluator(target=val['target'], search_id=val['search_id'], item_id=val['item_id'], k=10)
        print('Base validation NDCG:', ev.score(val['score']))
        del val
    test = combine(a.root, 'test', a.variant)
    tag = a.variant
    if a.e53_test is not None:
        test['e53'] = align(test, load(a.e53_test))
        norm = rank if a.e53_method == 'rank' else zscore
        test['score'] = (1-a.e53_weight)*norm(test, 'score') + a.e53_weight*norm(test, 'e53')
        tag += f'_e53_{a.e53_method}_{a.e53_weight:g}'
        print('E53 combination: test only; no common validation guaranteed.')
    sample = pd.read_csv(a.root/'data/sample_submission.csv', dtype={k:str for k in KEYS}, keep_default_na=False)
    assert len(test) == len(sample) == 979632
    assert not sample.duplicated(KEYS).any()
    sub = sample[KEYS].merge(test[KEYS+['score']], on=KEYS, how='left', validate='one_to_one', sort=False)
    assert np.isfinite(sub['score']).all()
    out = a.root/'submissions'/tag
    out.mkdir(parents=True, exist_ok=True)
    csv = out/'submission.csv'
    txt = out/'submission-top10.txt'
    sub.to_csv(csv, index=False)
    subprocess.run([sys.executable, str(a.root/'data/pack_submission.py'), str(csv), '--candidates', str(a.root/'data/test.csv.gz'), '--output', str(txt)], check=True)
    print('Submission:', txt)

if __name__ == '__main__':
    main()
