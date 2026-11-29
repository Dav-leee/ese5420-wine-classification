"""Generate manuscript numbers from audited CSVs and compile draft.pdf.

Requires the Tectonic LaTeX compiler on PATH. Ordinary experiment runs do not.
"""
from pathlib import Path
import argparse
import hashlib
import os
import shutil
import subprocess
import pandas as pd

ROOT = Path(__file__).resolve().parent
STYLE_HASH = 'c3fc2894e83d2517ca18b66741d6c595986d97957dc08ec08bb2125a7ec4555a'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--numbers-only', action='store_true')
    args = parser.parse_args()
    assert hashlib.sha256((ROOT / 'neurips_2026.sty').read_bytes()).hexdigest() == STYLE_HASH
    accuracy = pd.read_csv(ROOT / 'outputs/accuracy_summary.csv')
    paired = pd.read_csv(ROOT / 'outputs/paired_summary.csv')
    neighbor = pd.read_csv(ROOT / 'outputs/neighbor_summary.csv').set_index('metric')
    seeds = pd.read_csv(ROOT / 'outputs/seed_results.csv')
    macros = {}
    def add(prefix, row):
        for suffix, key in [('', 'mean'), ('Low', 'wine_low'), ('High', 'wine_high'),
                            ('SD', 'noise_sd'), ('Min', 'noise_min'), ('Max', 'noise_max')]:
            macros[prefix+suffix] = f'{row[key]*100:.2f}'
    def pair(q, metric):
        return paired[(paired.noise == q) & (paired.metric == metric)].iloc[0]
    add('KDrop', pair(100, 'knn_drop'))
    add('LDrop', pair(100, 'logistic_drop'))
    add('DropGap', pair(100, 'difference_in_drops'))
    add('BaseGap', pair(0, 'logistic_minus_knn'))
    add('ScaleGain', pair(0, 'scaling_gain'))
    add('PurityDrop', neighbor.loc['same_cultivar_drop'])
    for prefix, key in [('Retention', 'retention_0_to_100'), ('PurityZero', 'same_cultivar_0'),
                        ('PurityHundred', 'same_cultivar_100')]:
        add(prefix, neighbor.loc[key])
    for q, level in [(100, 'Hundred'), (200, 'TwoHundred')]:
        for model, label in [('knn', 'K'), ('logistic', 'L')]:
            row = accuracy[(accuracy.noise == q) & (accuracy.model == model)].iloc[0]
            macros[label+'Acc'+level] = f"{row['mean']*100:.2f}"
    macros['PositiveDraws'] = str(int((seeds[seeds.noise == 100].difference_in_drops > 0).sum()))
    base = pair(0, 'logistic_minus_knn')
    macros['BaseGapInterpretation'] = (
        'This conditional interval excludes zero, although the effect is small.' if base.wine_low > 0
        else 'This conditional interval includes zero, so these data do not clearly separate the models at baseline.')
    gaps = paired[paired.metric == 'logistic_minus_knn']
    supported = gaps[gaps.wine_low > 0].noise.astype(int).tolist()
    macros['GapInterpretation'] = ('The paired conditional intervals exclude zero in favor of logistic regression '
                                  'at noise levels '+', '.join(map(str, supported))+'.')
    drop = pair(100, 'difference_in_drops')
    macros['DropInterpretation'] = (
        'The paired conditional interval excludes zero; the comparison favors logistic regression '
        'under this evaluation design.' if drop.wine_low > 0 else
        'The paired conditional interval includes zero; the direction is not clearly resolved under this evaluation design.')
    text = '% Automatically generated; do not hand-edit reported numbers.\n'
    text += '\n'.join('\\newcommand{\\'+key+'}{'+value+'}' for key, value in macros.items())
    (ROOT / 'outputs/numbers.tex').write_text(text+'\n', encoding='utf-8')
    if args.numbers_only:
        return
    compiler = shutil.which('tectonic')
    if not compiler:
        raise RuntimeError('Install Tectonic or upload draft.tex, neurips_2026.sty and outputs/ to Overleaf.')
    env = os.environ.copy()
    cache = ROOT.parent / 'tmp/tex-export'
    if cache.exists():
        env['TECTONIC_CACHE_DIR'] = str(cache)
    subprocess.run([compiler, 'draft.tex', '--keep-logs'], cwd=ROOT, env=env, check=True)
    log = (ROOT / 'draft.log').read_text(encoding='utf-8', errors='replace')
    for problem in ['LaTeX Font Warning', 'undefined references', 'Overfull', 'Citation `']:
        if problem in log:
            raise RuntimeError('Inspect LaTeX log: '+problem)
    print('Built draft.pdf with unchanged official NeurIPS style and no font/overflow/reference warnings.')


if __name__ == '__main__':
    main()
