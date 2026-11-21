"""Compare SASRec, LightGCN and SASRec+LightGCN (representation-level fusion) on the test set.

python -m src.compare_lgcn                       # both datasets, every finished seed
Reads <dir>/{model}_seed{s}_top20.npz written by src.train and reports, per dataset:
mean (± std over seeds) test Recall@10 / NDCG@10, and the paired bootstrap change vs. SASRec
(per-user metric averaged over seeds, 10,000 resamples, 95% interval).
Writes results/lgcn_sasrec/comparison.csv and comparison.md.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

MODELS = [('sasrec', 'SASRec'), ('lightgcn', 'LightGCN'),
          ('sasrec_lgcn_add', 'SASRec + LightGCN (add)'), ('sasrec_lgcn_init', 'SASRec + LightGCN (init)')]
DATASETS = [('movielens', 'MovieLens-1M', 'results/lgcn_sasrec'), ('beauty', 'Amazon Beauty', 'results/beauty/lgcn_sasrec')]


def per_user(path, k=10):
    d = np.load(path); top = d['test_top20'][:, :k]; truth = np.asarray(d['test_truth'])
    match = top == truth[:, None]; hit = match.any(1)
    rank = match.argmax(1) + 1
    return hit.astype(float), np.where(hit, 1 / np.log2(rank + 1), 0.)


def main(args):
    rng = np.random.default_rng(0); rows = []
    for key, name, d in DATASETS:
        d = Path(d)
        seeds = sorted({int(p.stem.split('seed')[1].split('_')[0]) for p in d.glob('sasrec_seed*_top20.npz')})
        if not seeds: continue
        users = {}
        for m, _ in MODELS:
            ok = [s for s in seeds if (d / f'{m}_seed{s}_top20.npz').exists()]
            if ok: users[m] = (ok, [per_user(d / f'{m}_seed{s}_top20.npz') for s in ok])
        base_seeds = users['sasrec'][0]
        for m, label in MODELS:
            if m not in users: continue
            ok, vals = users[m]
            r10 = [v[0].mean() for v in vals]; n10 = [v[1].mean() for v in vals]
            row = {'dataset': name, 'model': label, 'seeds': len(ok), 'Recall@10': np.mean(r10), 'Recall@10_std': np.std(r10),
                   'NDCG@10': np.mean(n10), 'NDCG@10_std': np.std(n10)}
            common = [s for s in ok if s in base_seeds]
            if m != 'sasrec' and common:
                for j, met in enumerate(['Recall@10', 'NDCG@10']):
                    a = np.mean([users[m][1][ok.index(s)][j] for s in common], 0)
                    b = np.mean([users['sasrec'][1][base_seeds.index(s)][j] for s in common], 0)
                    idx = rng.integers(0, len(a), size=(args.boot, len(a)))
                    diff = (a - b)[idx].mean(1) / b.mean() * 100
                    row[f'{met}_vs_sasrec_%'] = (a - b).mean() / b.mean() * 100
                    row[f'{met}_ci_low_%'], row[f'{met}_ci_high_%'] = np.percentile(diff, [2.5, 97.5])
                row['paired_seeds'] = len(common)
            rows.append(row)
    df = pd.DataFrame(rows); out = Path('results/lgcn_sasrec'); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'comparison.csv', index=False)
    lines = ['| dataset | model | seeds | Recall@10 | NDCG@10 | Recall@10 vs SASRec (95% CI) | NDCG@10 vs SASRec (95% CI) |', '|---|---|---|---|---|---|---|']
    for r in df.to_dict('records'):
        ci = lambda met: '' if pd.isna(r.get(f'{met}_vs_sasrec_%', np.nan)) else \
            f"{r[f'{met}_vs_sasrec_%']:+.1f}% [{r[f'{met}_ci_low_%']:+.1f}, {r[f'{met}_ci_high_%']:+.1f}]"
        lines.append(f"| {r['dataset']} | {r['model']} | {r['seeds']} | {r['Recall@10']:.4f} ± {r['Recall@10_std']:.4f} | "
                     f"{r['NDCG@10']:.4f} ± {r['NDCG@10_std']:.4f} | {ci('Recall@10')} | {ci('NDCG@10')} |")
    (out / 'comparison.md').write_text('\n'.join(lines) + '\n', encoding='utf-8'); print('\n'.join(lines))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--boot', type=int, default=10000); main(ap.parse_args())
